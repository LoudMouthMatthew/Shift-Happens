# SHIFT HAPPENS — GPU V8 / CELL 2 — finite, research-question-only inference
# Run only after CELL 1 PASS. All outputs go to extensions/gpu_inference_v8/.
import gc, csv, warnings
from scipy.special import expit

CACHE=WORK/'artifacts'; CACHE.mkdir(exist_ok=True)
WAVECACHE=WORK/'wave_cache'; WAVECACHE.mkdir(exist_ok=True)
CHUNK=512
BATCH=64  # historical validation batch size; benchmark before increasing
CPU_THREADS=min(4,len(os.sched_getaffinity(0)))
torch.set_num_threads(1)
DEVICE=torch.device('cuda')
# Version the actual executed cell, including any user modifications.
try:
    CELL_SHA=digest(get_ipython().get_parent()['content']['code'].encode())
except Exception:
    try: CELL_SHA=digest(get_ipython().history_manager.input_hist_raw[-1].encode())
    except Exception: CELL_SHA='gpu_v8_worker_20261124_v1_authored_revision'
ENV={'session':SESSION,'utc':utc(),'protocol_sha256':PROTOCOL_SHA,'worker_code_sha256':CELL_SHA,'torch':str(torch.__version__),'numpy':np.__version__,'gpu':torch.cuda.get_device_name(0),'cuda':str(torch.version.cuda),'batch_size':BATCH,'chunk_size':CHUNK,'cpu_threads':CPU_THREADS,'budget_hours_estimated':HOURS,'cap_hours':MAX_HOURS,'reserve_cu':RESERVE_CU,'planning_rates':{'gpu':GPU_CU_PER_HOUR,'other':OTHER_CU_PER_HOUR},'cpu_b_active':CPU_B_ACTIVE}
LEDGER={}; RUNS={}; VERIFIED={}; ACCEPT={}; PLAN=[]; EXCLUSIONS=[]; INV={}

def read_obj(name,gen=None):
    b=bucket.blob(name,generation=gen)
    if gen is None: b.reload();gen=int(b.generation)
    return b.download_as_bytes(if_generation_match=int(gen),checksum='auto',raw_download=True,timeout=120)

def read_optional(rel):
    b=bucket.blob(f'{PREFIX}/{rel}')
    if not b.exists(): return None
    b.reload(); return read_obj(b.name,int(b.generation))

def put(rel,data):
    name=f'{PREFIX}/{rel}'; b=bucket.blob(name)
    try: b.upload_from_string(data,if_generation_match=0,checksum='crc32c',timeout=180)
    except PreconditionFailed: pass
    b.reload(); gen=int(b.generation)
    actual=read_obj(name,gen)
    if digest(actual)!=digest(data): raise RuntimeError(f'Immutable collision {name}')
    return {'name':name,'generation':gen,'sha256':digest(data),'bytes':len(data)}

def putj(rel,d): return put(rel,jb(d))

def refresh():
    global INV
    INV={}
    for p in ('production/','replication/','extensions/augmentation_mild_v1/','extensions/cpu_engineering_v14/'):
        for b in client.list_blobs(BUCKET_NAME,prefix=p):
            INV[b.name]={'name':b.name,'generation':int(b.generation),'bytes':int(b.size or 0),'crc32c':b.crc32c,'updated':str(b.updated)}
    log(f'Live inventory {len(INV):,} objects')

def get(name,expected=None):
    check_budget()
    if name not in INV: raise Blocked(f'Missing artifact {name}')
    e=INV[name]; target=CACHE/(fp(e)+Path(name).suffix)
    if not target.exists():
        data=read_obj(name,e['generation']); assert len(data)==e['bytes']
        c=google_crc32c.Checksum(data)
        assert not e['crc32c'] or base64.b64encode(c.digest()).decode()==e['crc32c']
        tmp=target.with_suffix(target.suffix+'.partial');tmp.write_bytes(data);tmp.replace(target)
    assert target.stat().st_size==e['bytes']
    if expected is not None: assert sha(target)==expected, f'SHA mismatch: {name}'
    else:
        c=google_crc32c.Checksum()
        with target.open('rb') as f:
            for block in iter(lambda:f.read(4*1024**2),b''):c.update(block)
        assert not e['crc32c'] or base64.b64encode(c.digest()).decode()==e['crc32c']
    return target

def getj(name,expected=None): return json.loads(get(name,expected).read_text())

def snapshot_cpu_b():
    passed=set(); failed=set(); complete=set(); evidence=[]
    for name in sorted(INV):
        if not name.startswith('extensions/cpu_engineering_v14/'):continue
        if not name.endswith('.json'):continue
        is_accept='/checkpoint_cpu_acceptance/' in name
        is_result='/items/unseen_named_mask/' in name or '/items/development_source_probe/' in name
        if not (is_accept or is_result):continue
        try:
            d=getj(name); r=d.get('inputs',{}).get('run',d.get('inputs',{})); ck=r.get('checkpoint_sha256'); cfg=r.get('config_sha256')
            if not ck or not cfg:continue
            k=(ck,cfg)
            if d.get('status')=='PASS' and is_accept:passed.add(k)
            elif is_accept and 'CPU predictions exceed reference tolerance' in d.get('error',''):failed.add(k)
            elif is_result and d.get('status')=='PASS':complete.add((k,d['inputs']['condition']))
            evidence.append({'name':name,'checkpoint_sha256':ck,'config_sha256':cfg,'status':d.get('status')})
        except BudgetStop:raise
        except Exception as e:log(f'CPU B evidence parse issue {name}: {e}')
    # A later PASS always takes precedence over older failures.
    return passed,failed-passed,complete,evidence

def discover():
    for name,expected in sorted(PINNED_EVALUATIONS.items()):
        check_budget()
        prefix=name.removesuffix('/evaluation/evaluation.json')
        try:
            ev=getj(name,expected); exp=ev['experiment']; cfgp=get(prefix+'/config.json',exp['config_sha256']); cfg=json.loads(cfgp.read_text())
            assert exp['config_text'].encode()==cfgp.read_bytes()
            assert exp['smoke'] is False and cfg['smoke'] is False
            assert ev['label_names']==LABELS and ev['threshold_policy']=='per-lead' and ev['threshold_source']=='development validation only'
            s=exp['held_out_dataset']; assert ev['manifest_sha256']==MH[s]==cfg['runtime']['manifest_sha256'];assert ev['label_map_sha256']==LH==cfg['runtime']['label_map_sha256']
            assert cfg['runtime']['mode']=='production' and cfg['runtime']['git_commit'] in (COMMIT,FROZEN_COMMIT)
            assert cfg['runtime']['n_test']==ev['n_test']==SOURCES[s]
            assert int((ROT[s].split=='val').sum())==ev['n_validation']
            assert cfg['holdout_dataset']==s and cfg['training_strategy']==exp['training_strategy'] and cfg['seed']==exp['seed']
            assert ('rescnn' if cfg['architecture']=='residual_cnn' else cfg['architecture'])==exp['architecture']
            aug=prefix.startswith('extensions/augmentation_mild_v1/')
            assert ('augmentation' in cfg)==aug
            if aug:assert cfg['augmentation']['seed']==2026 and cfg['augmentation']['config_sha256']==sha(AUG_PATH) and cfg['augmentation']['perturbations']==AUG
            pred={p['name']:p['sha256'] for p in ev['prediction_files']}
            assert len(ev['prediction_files'])==len(pred)==10 and set(pred)=={f'{s}_{l}.npz' for s in ('val','test') for l in LEAD_CONFIGS}
            required=[prefix+'/checkpoints/best.pt',prefix+'/checkpoints/latest.pt',prefix+'/run_summary.json',prefix+'/evaluation/results.csv']+[prefix+'/predictions/'+p for p in pred]
            assert all(p in INV and INV[p]['bytes']>0 for p in required)
            assert all(np.asarray(ev['thresholds'][str(l)]).shape==(4,) and np.isfinite(ev['thresholds'][str(l)]).all() and np.all((np.asarray(ev['thresholds'][str(l)])>=0)&(np.asarray(ev['thresholds'][str(l)])<=1)) for l in LEAD_CONFIGS)
            RUNS[prefix]={'path':prefix,'evaluation_sha256':expected,'exp':exp,'ev':ev,'cfg':cfg,'cfg_path':cfgp,'pred':pred,'aug':aug,'key':(exp['architecture'],exp['training_strategy'],s,exp['seed']),'stale_marker_observed':prefix+'/INCOMPLETE' in INV}
        except BudgetStop:raise
        except Exception as e:EXCLUSIONS.append({'stage':'discovery','run':prefix,'error':repr(e)});log(f'EXCLUDE {prefix}: {e!r}')
    log(f'Pinned eligible evaluated directories: {len(RUNS)}/58')

def rid(r):
    return {'path':r['path'],'key':list(r['key']),'checkpoint_sha256':r['exp']['checkpoint_sha256'],'config_sha256':r['exp']['config_sha256'],'evaluation_sha256':r['evaluation_sha256'],'augmented':r['aug'],'manifest_sha256':MH[r['key'][2]]}
def ckkey(r):return (r['exp']['checkpoint_sha256'],r['exp']['config_sha256'])

def pred(r,split,lead):
    n=f'{split}_{lead}.npz'; p=get(r['path']+'/predictions/'+n,r['pred'][n]); b=load_predictions(p)
    assert b['metadata']['experiment']==r['exp'] and b['metadata']['split']==split and b['metadata']['lead_count']==lead
    return align_predictions(b,ROT[r['key'][2]])

def metrics(y,p,t=None):
    d=compute_metrics(y,p,np.ones_like(y,dtype=bool),thresholds=t,label_names=LABELS)
    return {k:float(v) if np.isfinite(v) else None for k,v in d.items()}

def verify_run(r):
    key=fp(rid(r)); rel=f'provenance/{key}.json'
    # Always validate checkpoint bytes before deserialization; do not trust marker or prior report alone.
    ck=get(r['path']+'/checkpoints/best.pt',r['exp']['checkpoint_sha256'])
    if key in VERIFIED:return ck
    report=read_optional(rel)
    if report is not None:
        q=json.loads(report);assert q['run']==rid(r) and q['status']=='PASS';VERIFIED[key]=q;return ck
    rows=pd.read_csv(get(r['path']+'/evaluation/results.csv'))
    checks=0; maxdiff=0.
    for L in LEAD_CONFIGS:
        va=pred(r,'val',L);te=pred(r,'test',L)
        t=select_f1_thresholds(va['y_true'],va['y_prob'],va['label_mask'])
        np.testing.assert_allclose(t,r['ev']['thresholds'][str(L)],rtol=0,atol=1e-12)
        m=metrics(te['y_true'],te['y_prob'],t)
        sel=rows[(rows.lead_count==L)&(rows.evaluation_split=='test')]
        for label in LABELS+['macro']:
            for met in ('auroc','auprc','f1'):
                x=sel[(sel.diagnosis==label)&(sel.metric==met)]
                assert len(x)==1
                assert x.iloc[0].checkpoint_sha256==r['exp']['checkpoint_sha256'] and x.iloc[0].config_sha256==r['exp']['config_sha256']
                if met=='f1':assert x.iloc[0].threshold_source=='val'
                k=f'macro_{met}' if label=='macro' else f'{label}/{met}'
                diff=abs(float(x.iloc[0].value)-m[k]);assert diff<1e-10,(k,diff)
                maxdiff=max(maxdiff,diff);checks+=1
    q={'run':rid(r),'status':'PASS','all_ten_prediction_hashes_verified':True,'checkpoint_sha256_verified':True,'recomputed_metric_checks':checks,'max_difference':maxdiff,'stale_incomplete_marker_observed':r['stale_marker_observed'],'marker_policy':'Retained, not deleted; selected checkpoint and complete saved evaluation independently verified.'}
    putj(rel,q);VERIFIED[key]=q;log(f'P0 verified {r["path"]}: {checks} point metrics')
    return ck

def model_for(r):
    ck=verify_run(r);m=_build_model(r['cfg'],len(LABELS)).cpu()
    p=load_checkpoint(ck,model=m,map_location='cpu',strict=True,restore_rng=False)
    md=p['metadata'];assert md['architecture']==r['cfg']['architecture'] and md['held_out_dataset']==r['key'][2] and md['training_strategy']==r['key'][1] and md['mode']=='production' and md['smoke'] is False
    if r['aug']:assert md['augmentation']['config_sha256']==sha(AUG_PATH) and md['augmentation']['seed']==2026
    # The checkpoint config predates final n_test insertion. Compare every other field.
    saved=json.loads(json.dumps(p['config'])); final=json.loads(json.dumps(r['cfg']))
    saved.get('runtime',{}).pop('n_test',None);final['runtime'].pop('n_test',None)
    assert saved==final,'Checkpoint config differs from evaluated configuration beyond final n_test'
    del p
    return m.requires_grad_(False).eval().to(DEVICE)

def precision(mode):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=(mode=='historical_cuda')
    torch.backends.cudnn.benchmark=False
    torch.set_float32_matmul_precision('highest')

def named(x,n):
    names=NAMED[n] if isinstance(n,str) else LEAD_CONFIGS[n]
    mask=torch.tensor([l in names for l in LEAD_ORDER],dtype=torch.bool,device=x.device)
    return x.masked_fill(~mask[None,:,None],0)

def load_rows(rows):
    ds=ECGDataset(rows.to_dict('records'),data_root=DATA_ROOT,label_columns=LABELS,label_mask_columns=[],verify_waveform_hash=True)
    with ThreadPoolExecutor(max_workers=CPU_THREADS) as pool:items=list(pool.map(ds.__getitem__,range(len(ds))))
    batch=collate_ecg(items);assert batch['record_key']==rows.record_key.tolist()
    assert batch['waveform'].shape==(len(rows),12,5000) and batch['time_mask'].shape==(len(rows),5000)
    return batch['waveform'].contiguous(),batch['time_mask'].contiguous()

def rows_for(source,split):return ROT[source][ROT[source].split==split].reset_index(drop=True)

def wave_chunk(source,split,start,stop):
    rows=rows_for(source,split).iloc[start:stop]
    ident={'manifest':MH[source],'source':source,'split':split,'start':start,'stop':stop,'loader':SOURCE_HASHES['src/data/loader.py'],'preprocessing':SOURCE_HASHES['src/data/preprocessing.py'],'data_config':SOURCE_HASHES['configs/data.json']}
    k=fp(ident); path=WAVECACHE/(k+'.npz'); mark=WAVECACHE/(k+'.json')
    if path.exists() and mark.exists():
        d=json.loads(mark.read_text());assert d['identity']==ident and sha(path)==d['sha256']
        with np.load(path,allow_pickle=False) as a:
            assert np.array_equal(a['keys'],rows.record_key.to_numpy(str))
            return torch.from_numpy(a['x'].copy()),torch.from_numpy(a['tm'].copy()),rows
    check_budget();x,tm=load_rows(rows)
    # Local cache only. Never upload raw or preprocessed waveforms to new GCS paths.
    if shutil.disk_usage(WAVECACHE).free>15*1024**3:
        tmp=path.with_suffix('.partial')
        with tmp.open('wb') as f:np.savez(f,x=x.numpy(),tm=tm.numpy(),keys=rows.record_key.to_numpy(str))
        tmp.replace(path);mark.write_bytes(jb({'identity':ident,'sha256':sha(path)}))
    return x,tm,rows

def forward(m,x,tm,rep=False):
    out=[]
    with torch.inference_mode():
        for start in range(0,len(x),BATCH):
            check_budget()
            a=x[start:start+BATCH].to(DEVICE);b=tm[start:start+BATCH].to(DEVICE)
            z=m.forward_features(a,b) if rep else torch.sigmoid(m(a,b))
            assert torch.isfinite(z).all()
            out.append(z.cpu().numpy().copy())
    return np.concatenate(out)

def acceptance(r,m):
    k=fp({'run':rid(r),'protocol':PROTOCOL_SHA,'worker':CELL_SHA,'batch':BATCH});rel=f'acceptance/{k}.json'
    if k in ACCEPT:return ACCEPT[k]
    old=read_optional(rel)
    if old is not None:
        d=json.loads(old);assert d['run']==rid(r);ACCEPT[k]=d;return d
    rows=rows_for(r['key'][2],'val'); ix=np.sort(np.random.default_rng(2026).choice(len(rows),128,replace=False)); sample=rows.iloc[ix]
    x,tm=load_rows(sample); refs={l:pred(r,'val',l)['y_prob'][ix] for l in (2,12)}
    modes={}
    for mode in PROTOCOL['precision_modes']:
        precision(mode); details={};t0=time.monotonic()
        for L in (2,12):
            a=forward(m,named(x,L),tm);b=forward(m,named(x,L),tm)
            repeat=np.max(np.abs(a-b));error=np.abs(a-refs[L]);ok=np.allclose(a,refs[L],rtol=PROTOCOL['acceptance_rtol'],atol=PROTOCOL['acceptance_atol']) and repeat<=2e-6
            details[str(L)]={'pass':bool(ok),'max_abs_reference_error':float(error.max()),'mean_abs_reference_error':float(error.mean()),'max_repeat_error':float(repeat)}
        modes[mode]={'pass':all(v['pass'] for v in details.values()),'leads':details,'seconds':time.monotonic()-t0}
    d={'run':rid(r),'modes':modes,'sample_record_keys_sha256':fp(sample.record_key.tolist()),'sample_n':len(sample),'split':'val'}
    putj(rel,d);ACCEPT[k]=d;log(f'GPU acceptance {r["path"]}: '+str({a:b['pass'] for a,b in modes.items()}));return d

def seed_for(key,pert,lead):
    return int.from_bytes(hashlib.sha256(f'{CPU_B_PROTOCOL}|2026|{key}|{pert}|{lead}'.encode()).digest()[:8],'little')%(2**63-1)

def corrupt(x,tm,keys,lead,pert):
    # Exact per-record seed and single-operation policy used by CPU B.
    def one(i):
        return apply_perturbations(x[i],tm[i],lead,torch.Generator().manual_seed(seed_for(keys[i],pert,lead)),{pert:AUG[pert]})
    with ThreadPoolExecutor(max_workers=CPU_THREADS) as pool: a=torch.stack(list(pool.map(one,range(len(x)))))
    assert torch.isfinite(a).all() and torch.equal(a,apply_lead_mask(a,lead))
    assert not torch.count_nonzero(a.masked_select(~tm[:,None,:].expand_as(a))).item()
    return a

# Queue grouping completes scientifically matched comparisons rather than isolated runs.
def build_plan(passed,failed,complete):
    core=defaultdict(list);aug=defaultdict(list)
    for r in RUNS.values():(aug if r['aug'] else core)[r['key']].append(r)
    def unique(d,k):
        a=d.get(k,[])
        if len(a)==1:return a[0]
        if a:EXCLUSIONS.append({'stage':'queue','identity':list(k),'reason':'ambiguous distinct directory identities; no held-out-based selection','directories':[v['path'] for v in a]})
        return None
    pairs=[]; original=[]; augmented=[];rep=[]
    for arch in ('rescnn','waveform_transformer'):
        for source in SOURCES:
            for seed in (42,43,44):
                a=unique(core,(arch,'standard',source,seed));b=unique(core,(arch,'structured_lead_dropout',source,seed))
                if a and b:(original if seed==42 else rep).append([a,b])
            for strat in ('standard','structured_lead_dropout'):
                k=(arch,strat,source,42);a=unique(core,k);b=unique(aug,k)
                if a and b:pairs.append([a,b])
            a=unique(aug,(arch,'standard',source,42));b=unique(aug,(arch,'structured_lead_dropout',source,42))
            if a and b:augmented.append([a,b])
    # Current observed CPU B failures are deterministic reference-gate blocks.
    # Never take over a CPU B-accepted/unknown original checkpoint while it is active.
    def gpu_original(rs):return not CPU_B_ACTIVE or all(ckkey(r) in failed and ckkey(r) not in passed for r in rs)
    def task(priority,rq,kind,rs,cond):
        PLAN.append({'priority':priority,'rq':rq,'kind':kind,'runs':[r['path'] for r in rs],'condition':cond})
    # P1: original unseen masks (blocked CPU B pairs only when active).
    for mask in NAMED:
        for rs in original:
            if gpu_original(rs):task(1,'RQ1','unseen',rs,mask)
            else:EXCLUSIONS.append({'stage':'ownership','kind':'unseen','condition':mask,'runs':[r['path'] for r in rs],'reason':'CPU B accepted/unknown; reserved while active'})
    # P2/P4: same-backend clean/corrupt experiment is distinct from CPU B's
    # saved-reference baseline. Prefer pairs whose original failed CPU gate.
    pairs.sort(key=lambda rs:(ckkey(rs[0]) not in failed,rs[0]['key'][2],rs[0]['key'][0],rs[0]['key'][1]))
    for rs in pairs:task(2,'RQ3','corruption',rs,2)
    for rs in original:
        if gpu_original(rs):task(3,'RQ2','embedding',rs,2)
        else:EXCLUSIONS.append({'stage':'ownership','kind':'embedding','condition':2,'runs':[r['path'] for r in rs],'reason':'CPU B reserved'})
    for rs in pairs:task(4,'RQ3','corruption',rs,12)
    for rs in original:
        if gpu_original(rs):task(5,'RQ2','embedding',rs,12)
        else:EXCLUSIONS.append({'stage':'ownership','kind':'embedding','condition':12,'runs':[r['path'] for r in rs],'reason':'CPU B reserved'})
    if ENABLE_REPLICATION_CONFIRMATION:
        for mask in NAMED:
            for rs in rep:task(6,'RQ1','unseen',rs,mask)
    if ENABLE_AUGMENTED_EXTENSIONS:
        for mask in NAMED:
            for rs in augmented:task(7,'RQ1/RQ3','unseen',rs,mask)
        for L in (2,12):
            for rs in augmented:task(7,'RQ2/RQ3','embedding',rs,L)
    # Avoid starving RQ2 behind the expensive complete RQ3 sweep. First
    # complete P1, then give each architecture an initial matched P2 pair,
    # then P3, then the remaining P2 work. All remain ahead of P4–P7.
    p1=[q for q in PLAN if q['priority']==1]
    p2=[q for q in PLAN if q['priority']==2]
    p3=[q for q in PLAN if q['priority']==3]
    initial=[]; seen=set()
    for q in p2:
        arch=RUNS[q['runs'][0]]['key'][0]
        if arch not in seen:initial.append(q);seen.add(arch)
    tail=[q for q in PLAN if q['priority']>=4]
    ordered=p1+initial+p3+[q for q in p2 if q not in initial]+tail
    PLAN[:]=ordered
    return ordered

# Durable job chunks store only probabilities/embeddings and exact record keys.
# For RQ3, clean and all five perturbations for BOTH checkpoints are computed
# on identical record batches and committed together.
def job_spec(q,rs,mode):
    return {'task':q,'runs':[rid(r) for r in rs],'protocol_sha256':PROTOCOL_SHA,'worker_code_sha256':CELL_SHA,'precision':mode,'batch':BATCH,'chunk':CHUNK,'backend':'A100','torch':str(torch.__version__)}

def npz_bytes(arrays):
    b=io.BytesIO();np.savez_compressed(b,**arrays);return b.getvalue()

def validate_chunk(raw,rows,fields,job,split,start,stop):
    with np.load(io.BytesIO(raw),allow_pickle=False) as a:
        assert set(a.files)=={'keys','metadata',*fields}
        assert json.loads(str(a['metadata'].item()))=={'job':job,'split':split,'start':start,'stop':stop}
        assert np.array_equal(a['keys'],rows.record_key.to_numpy(str))
        out={k:a[k].copy() for k in fields}
    for k,v in out.items():assert v.ndim==2 and len(v)==len(rows) and np.isfinite(v).all()
    return out

def split_job(q,rs,models,mode,split,spec):
    source=rs[0]['key'][2]; assert all(r['key'][2]==source for r in rs)
    rows=rows_for(source,split);job=fp(spec);kind=q['kind'];cond=q['condition'];rep=kind=='embedding'
    assert not rep or split in ('train','val')
    conditions=['clean',*AUG] if kind=='corruption' else ['clean']
    fields=[f'm{i}_{c}' for i in range(len(rs)) for c in conditions]
    pieces={k:[] for k in fields}; commits=[]
    for start in range(0,len(rows),CHUNK):
        check_budget();stop=min(start+CHUNK,len(rows));rr=rows.iloc[start:stop]
        stem=f'chunks/{job}/{split}/{start:08d}'; old=read_optional(stem+'.json')
        if old is not None:
            cm=json.loads(old);assert cm['job']==job and cm['split']==split and cm['start']==start and cm['stop']==stop
            art=cm['artifact'];raw=read_obj(art['name'],art['generation']);assert digest(raw)==art['sha256']
            vals=validate_chunk(raw,rr,fields,job,split,start,stop)
        else:
            # A crash after data upload but before the commit is recoverable.
            orphan=read_optional(stem+'.npz')
            if orphan is not None:
                vals=validate_chunk(orphan,rr,fields,job,split,start,stop);raw=orphan
            else:
                x,tm,rr2=wave_chunk(source,split,start,stop);assert rr2.record_key.tolist()==rr.record_key.tolist()
                vals={};keys=rr.record_key.tolist()
                for c in conditions:
                    check_budget(); xx=named(x,cond) if c=='clean' else corrupt(x,tm,keys,cond,c)
                    for i,m in enumerate(models):vals[f'm{i}_{c}']=forward(m,xx,tm,rep)
                    del xx
                raw=npz_bytes({'keys':rr.record_key.to_numpy(str),'metadata':np.asarray(json.dumps({'job':job,'split':split,'start':start,'stop':stop})),**vals})
                vals=validate_chunk(raw,rr,fields,job,split,start,stop)
            art=put(stem+'.npz',raw);cm={'job':job,'split':split,'start':start,'stop':stop,'artifact':art};putj(stem+'.json',cm)
        for k,v in vals.items():
            width=(rs[int(k[1:k.index('_')])]['cfg']['model'].get('channels',[64,128,256,256])[-1] if rs[int(k[1:k.index('_')])]['cfg']['architecture']=='residual_cnn' else rs[int(k[1:k.index('_')])]['cfg']['model'].get('d_model',128)) if rep else 4
            assert v.shape==(len(rr),width)
            if not rep:assert ((v>=0)&(v<=1)).all()
            pieces[k].append(v)
        commits.append(cm)
        if start==0 or stop==len(rows) or (start//CHUNK)%10==0:log(f'P{q["priority"]} {kind} {source} {cond} {split}: {stop:,}/{len(rows):,}')
    a={k:np.concatenate(v) for k,v in pieces.items()}
    manifest={'job':job,'spec':spec,'split':split,'n_records':len(rows),'record_keys_sha256':fp(rows.record_key.tolist()),'fields':{k:list(v.shape) for k,v in a.items()},'chunks':commits}
    artifact=putj(f'inference_manifests/{job}/{split}.json',manifest)
    return a,rows,artifact

def score(y,p,t):return metrics(y,p,t)
def dif(a,b):return {k:(None if a[k] is None or b[k] is None else a[k]-b[k]) for k in a}

def run_science(q,rs,models,mode,spec):
    kind=q['kind'];cond=q['condition'];job=fp(spec);out={'job':job,'spec':spec,'status':'PASS','outputs':{}}
    if kind=='unseen':
        va,vr,vmanifest=split_job(q,rs,models,mode,'val',spec)
        thresholds=[select_f1_thresholds(vr[LABELS].to_numpy(float),va[f'm{i}_clean'],None) for i in range(len(rs))]
        te,tr,tmanifest=split_job(q,rs,models,mode,'test',spec);y=tr[LABELS].to_numpy(float)
        results=[score(y,te[f'm{i}_clean'],thresholds[i]) for i in range(len(rs))]
        official_count=len(NAMED[cond]);official=[]
        for r in rs:
            ref=pred(r,'test',official_count)
            assert np.array_equal(ref['record_key'],tr.record_key.to_numpy())
            official.append(score(y,ref['y_prob'],np.array(r['ev']['thresholds'][str(official_count)])))
        out['outputs']={'val':vmanifest,'test':tmanifest,'lead_names':list(NAMED[cond]),'thresholds':[t.tolist() for t in thresholds],'threshold_source':'development validation only','metrics':results,'structured_minus_standard':dif(results[1],results[0]),'n_test':len(tr),'official_same_count_lead_names':list(LEAD_CONFIGS[official_count]),'official_saved_reference_metrics':official,'unseen_minus_official_reference':[dif(results[i],official[i]) for i in range(len(rs))],'official_reference_caveat':'Saved official predictions may differ numerically from current GPU; validation acceptance gate applied.'}
    elif kind=='corruption':
        te,tr,tmanifest=split_job(q,rs,models,mode,'test',spec);y=tr[LABELS].to_numpy(float)
        results=[]
        for i,r in enumerate(rs):
            t=np.array(r['ev']['thresholds'][str(cond)]);clean=score(y,te[f'm{i}_clean'],t)
            ref=pred(r,'test',cond);assert np.array_equal(ref['record_key'],tr.record_key.to_numpy())
            refm=score(y,ref['y_prob'],t);err=np.abs(te[f'm{i}_clean']-ref['y_prob'])
            # Primary contrasts use the fresh GPU clean predictions, not a mixture of backends.
            cor={c:score(y,te[f'm{i}_{c}'],t) for c in AUG}
            results.append({'clean':clean,'clean_saved_reference':refm,'clean_minus_reference':dif(clean,refm),'clean_reference_probability_max_abs':float(err.max()),'clean_reference_probability_mean_abs':float(err.mean()),'corrupted':cor,'degradation':{c:dif(clean,cor[c]) for c in AUG},'thresholds':t.tolist()})
        out['outputs']={'test':tmanifest,'n_test':len(tr),'lead_count':cond,'metrics':results,'augmentation_robustness_interaction':{c:dif(results[0]['degradation'][c],results[1]['degradation'][c]) for c in AUG},'interpretation':'positive interaction = augmented model lost less metric performance than original under matched corruption; supports paired cluster bootstrap on stored predictions'}
    elif kind=='embedding':
        manifests={};bundle_metadata=[]
        for split in ('train','val'):
            a,rr,artifact=split_job(q,rs,models,mode,split,spec);assert rs[0]['key'][2] not in set(rr.dataset);manifests[split]=artifact
        for r in rs:
            ck=get(r['path']+'/checkpoints/best.pt',r['exp']['checkpoint_sha256'])
            provenance=make_provenance(ck,r['cfg_path'],source_commit=COMMIT)
            bundle_metadata.append({**provenance,'lead_count':cond,'lead_names':list(LEAD_CONFIGS[cond]),'representation':REPRESENTATION})
        out['outputs']={'manifests':manifests,'bundle_metadata':bundle_metadata,'representation':REPRESENTATION,'split_policy':'canonical development train and val only','downstream':'CPU reconstructs EmbeddingBundle per model and split using chunk fields m0_clean/m1_clean; repository fit_source_probe; no held-out features'}
    else:raise ValueError(kind)
    return out

def execute(q):
    rs=[RUNS[p] for p in q['runs']];key=fp({'task':q,'runs':[rid(r) for r in rs],'protocol':PROTOCOL_SHA,'worker':CELL_SHA,'batch':BATCH})
    rel=f'items/{q["kind"]}/{key}.json'
    old=read_optional(rel)
    if old is not None:
        d=json.loads(old);assert d['status']=='PASS' and d['key']==key and d['result_sha256']==fp(d['result']);LEDGER[key]={'status':'REUSED','task':q};log(f'REUSED P{q["priority"]} {q["kind"]} {q["condition"]}');return
    models=[]
    try:
        check_budget();log(f'START P{q["priority"]} {q["rq"]} {q["kind"]} {q["condition"]} {q["runs"]}')
        # An already-tested incompatible checkpoint need not be loaded again.
        prior_tests=[ACCEPT.get(fp({'run':rid(r),'protocol':PROTOCOL_SHA,'worker':CELL_SHA,'batch':BATCH})) for r in rs]
        if all(t is not None for t in prior_tests) and not any(all(t['modes'][mode]['pass'] for t in prior_tests) for mode in PROTOCOL['precision_modes']):
            raise Blocked('Previously verified absence of common passing GPU precision mode')
        if any(t is not None and not any(m['pass'] for m in t['modes'].values()) for t in prior_tests):
            raise Blocked('A required checkpoint previously failed both GPU precision modes')
        for r in rs:models.append(model_for(r))
        tests=[acceptance(r,m) for r,m in zip(rs,models)]
        common=[mode for mode in PROTOCOL['precision_modes'] if all(t['modes'][mode]['pass'] for t in tests)]
        if not common:raise Blocked('No common predefined GPU precision mode passed numerical validation gate; no test inference')
        mode=common[0];precision(mode);spec=job_spec(q,rs,mode)
        result=run_science(q,rs,models,mode,spec)
        putj(rel,{'key':key,'status':'PASS','task':q,'result':result,'result_sha256':fp(result),'completed_utc':utc()})
        LEDGER[key]={'status':'PASS','task':q};log(f'PASS P{q["priority"]} {q["kind"]} {q["condition"]}')
    except Exception as e:
        st='DEFERRED' if isinstance(e,BudgetStop) else 'BLOCKED' if isinstance(e,Blocked) else 'FAIL'
        LEDGER[key]={'status':st,'task':q,'error':repr(e)}
        putj(f'attempts/{SESSION}/{key}_{time.time_ns()}.json',{'key':key,'status':st,'task':q,'error':repr(e),'traceback':traceback.format_exc(),'utc':utc()})
        log(f'{st}: {e!r}')
        if isinstance(e,BudgetStop):raise
    finally:
        models.clear();gc.collect();torch.cuda.empty_cache()

# Synthetic exact contract tests before any inference.
def smoke():
    x=torch.randn(3,12,5000,generator=torch.Generator().manual_seed(2026));tm=torch.ones(3,5000,dtype=torch.bool);tm[0,3000:]=False;x=x.masked_fill(~tm[:,None,:],0)
    for L in LEAD_CONFIGS:assert torch.equal(named(x,L),apply_lead_mask(x,L))
    for n,names in NAMED.items():
        a=named(x,n);assert torch.equal(a[:,[LEAD_ORDER.index(l) for l in names]],x[:,[LEAD_ORDER.index(l) for l in names]])
        assert not a[:,[i for i,l in enumerate(LEAD_ORDER) if l not in names]].count_nonzero()
    for L in (2,12):
        for c in AUG:
            a=corrupt(x,tm,['a','b','c'],L,c);b=corrupt(x,tm,['a','b','c'],L,c);assert torch.equal(a,b)
    log('Named mask and matched perturbation synthetic gates PASS')

error=None
try:
    putj(f'protocols/{PROTOCOL_SHA}.json',PROTOCOL);putj(f'sessions/{SESSION}/environment.json',ENV)
    smoke();refresh();passed,failed,complete,evidence=snapshot_cpu_b();discover()
    log(f'CPU B accepted={len(passed)} reference-blocked={len(failed)} completed result keys={len(complete)}')
    queue=build_plan(passed,failed,complete)
    putj(f'sessions/{SESSION}/queue.json',{'queue':queue,'exclusions':EXCLUSIONS,'cpu_b_active':CPU_B_ACTIVE,'cpu_b_evidence':evidence,'cpu_b_accepted':sorted(map(list,passed)),'cpu_b_blocked':sorted(map(list,failed)),'runs':[rid(r) for r in RUNS.values()]})
    log('Queue counts: '+str(dict(Counter(f'P{q["priority"]} {q["kind"]}' for q in queue))))
    # Only enter conditional tiers when all eligible primary comparisons pass/reuse.
    for q in queue:
        check_budget()
        if q['priority']>=6 and any(v['status'] not in ('PASS','REUSED') for v in LEDGER.values() if v['task']['priority']<=5):
            log('Conditional extensions withheld: unresolved primary task(s)');break
        execute(q)
    log('Finite eligible queue exhausted or conditional tiers withheld; no idle polling')
except BudgetStop as e:log(str(e))
except Exception as e:
    error=repr(e);log(f'Worker-level error: {error}');putj(f'sessions/{SESSION}/worker_issue.json',{'error':error,'traceback':traceback.format_exc(),'utc':utc()})
finally:
    summary={'session':SESSION,'completed_utc':utc(),'protocol_sha256':PROTOCOL_SHA,'worker_code_sha256':CELL_SHA,'elapsed_hours':(time.monotonic()-START)/3600,'estimated_budget_hours':HOURS,'outcomes':dict(Counter(v['status'] for v in LEDGER.values())),'task_ledger':LEDGER,'planned':len(PLAN),'not_attempted':len(PLAN)-len(LEDGER),'exclusions':EXCLUSIONS,'worker_error':error,'no_training':True,'no_raw_download':True,'no_original_writes':True,'cpu_b_active_at_launch':CPU_B_ACTIVE,'limitations':['Budget is estimated from user-configurable assumed rates, not live CU telemetry.','CPU B active accepted/unknown original masks and embeddings reserved; no automatic takeover.','RQ3 same-GPU clean/corrupted matched protocol is distinct from CPU B saved-reference comparison and may overlap individual corruption conditions.','Ambiguous Chapman CNN augmentation identities excluded without selecting by held-out score.','PASS requires complete split coverage, not merely a completed chunk.','Colab may terminate early; re-run cells with updated CU balance to recover matching immutable chunks.']}
    final=putj(f'sessions/{SESSION}/FINAL_HANDOFF.json',summary);log(f'GPU V8 FINISHED {summary["outcomes"]}');log(f'gs://{BUCKET_NAME}/{final["name"]}');log(f'SHA256 {final["sha256"]}')
