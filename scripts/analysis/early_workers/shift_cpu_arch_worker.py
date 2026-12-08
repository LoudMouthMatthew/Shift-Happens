"""CPU A: frozen ResCNN vs Waveform Transformer paired group bootstrap.
No training, no test-threshold selection, no edits to source/GPU/old CPU outputs.
"""
from __future__ import annotations
import hashlib, json, os, subprocess, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path
from google.cloud import storage

REPO=Path('/content/Shift-Happens')
WORK=Path('/content/shift_cpu_arch')
BUCKET='shift-happens-514706-data'
COMMIT='4d64b1cdd2910f1da7f99a583e31c8d15929b2ac'
PREFIX='extensions/cpu_analysis_v4/architecture_bootstrap_n2000_seed2026'
DATASETS=('PTB-XL','Georgia','Chapman-Shaoxing','Ningbo')
LEADS=(12,6,4,3,2)
STRATEGIES=('standard','structured_lead_dropout')
N_BOOTSTRAP=2000
BOOT_SEED=2026
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
sys.path.insert(0,str(REPO))
os.chdir(REPO)
from src.evaluation.results import load_predictions
from src.evaluation.bootstrap import paired_bootstrap, write_bootstrap

CLIENT=storage.Client()
B=CLIENT.bucket(BUCKET)
WORK.mkdir(exist_ok=True,parents=True)

def stamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def say(s):
    print(f'[{stamp()}] {s}',flush=True)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(8*1024*1024),b''):
            h.update(part)
    return h.hexdigest()

def slug(s):
    return s.lower().replace('-','').replace(' ','_')

def get(name,dest):
    dest=Path(dest)
    if dest.exists():
        return dest
    obj=B.blob(name)
    obj.reload()
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_name(dest.name+'.download')
    tmp.unlink(missing_ok=True)
    try:
        obj.download_to_filename(str(tmp),timeout=900)
        if obj.metadata and obj.metadata.get('sha256') and sha(tmp)!=obj.metadata['sha256']:
            raise RuntimeError('Download SHA256 differs from GCS object metadata: '+name)
        os.replace(tmp,dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest

def put(path,name):
    path=Path(path)
    h=sha(path)
    obj=B.blob(name)
    if obj.exists():
        obj.reload()
        if not obj.metadata or obj.metadata.get('sha256')!=h or obj.size!=path.stat().st_size:
            raise RuntimeError('Existing GCS object incompatible: '+name)
        return h
    obj.metadata={'sha256':h}
    try:
        obj.upload_from_filename(str(path),if_generation_match=0,timeout=900)
    except Exception:
        obj.reload()
        if not obj.metadata or obj.metadata.get('sha256')!=h or obj.size!=path.stat().st_size:
            raise
    obj.reload()
    if not obj.metadata or obj.metadata.get('sha256')!=h or obj.size!=path.stat().st_size:
        raise RuntimeError('Upload did not verify: '+name)
    return h

def put_json(data,name):
    tmp=WORK/'temp'/ (hashlib.sha256(name.encode()).hexdigest()+'.json')
    tmp.parent.mkdir(parents=True,exist_ok=True)
    tmp.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n')
    try: return put(tmp,name)
    finally: tmp.unlink(missing_ok=True)

def inventory():
    roots={}
    for prefix in ('production/','replication/'):
        for obj in CLIENT.list_blobs(BUCKET,prefix=prefix):
            if obj.name.endswith('/predictions/test_2.npz'):
                root=obj.name.removesuffix('/predictions/test_2.npz')
                if root in roots: raise RuntimeError('Duplicate GCS run root: '+root)
                roots[root]=obj.name
    if len(roots)!=40: raise RuntimeError(f'Expected 40 frozen runs, discovered {len(roots)}')
    mapping={}
    for i,(root,name) in enumerate(sorted(roots.items()),1):
        p=get(name,WORK/'inputs'/root/'test_2.npz')
        meta=load_predictions(p)['metadata']
        exp=meta['experiment']
        key=(exp['seed'],exp['held_out_dataset'],exp['architecture'],exp['training_strategy'])
        if meta['lead_count']!=2 or meta['split']!='test' or exp['smoke']:
            raise RuntimeError('Invalid test metadata: '+root)
        if key in mapping: raise RuntimeError(f'Duplicate run identity: {key}')
        if exp['seed'] not in (42,43,44) or key[1] not in DATASETS or key[2] not in ('rescnn','waveform_transformer') or key[3] not in STRATEGIES:
            raise RuntimeError(f'Unexpected run identity: {key}')
        mapping[key]=root
        if i%10==0: say(f'Frozen test inventory verified {i}/40')
    return mapping

def verify_done(remote,inputs,expected):
    marker=B.blob(remote+'/COMPLETE.json')
    if not marker.exists():
        return False
    m=json.loads(marker.download_as_text())
    for k,v in expected.items():
        if m.get(k)!=v: raise RuntimeError(f'Incompatible saved marker {remote}: {k}')
    if m.get('input_sha256')!=inputs:
        raise RuntimeError('Existing marker inputs differ: '+remote)
    for filename in ('bootstrap.csv','bootstrap.json'):
        h=m.get('files',{}).get(filename)
        if not h: raise RuntimeError('Missing committed hash: '+remote+'/'+filename)
        obj=B.blob(remote+'/'+filename)
        obj.reload()
        if not obj.metadata or obj.metadata.get('sha256')!=h:
            raise RuntimeError('Committed file hash mismatch: '+remote+'/'+filename)
    return True

def main():
    actual=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    if actual!=COMMIT: raise RuntimeError('Wrong source commit')
    source_sha=sha(Path(__file__))
    say('Frozen source verified; architecture bootstrap worker code SHA256='+source_sha)
    mapping=inventory()
    jobs=[]
    for seed in (42,43,44):
        for held in DATASETS:
            for strategy in STRATEGIES:
                ref=mapping.get((seed,held,'rescnn',strategy))
                cand=mapping.get((seed,held,'waveform_transformer',strategy))
                if (ref is None)!=(cand is None):
                    raise RuntimeError(f'Unmatched architecture run {seed}/{held}/{strategy}')
                if ref is not None:
                    for lead in LEADS:
                        jobs.append((seed,held,strategy,lead,ref,cand))
    if len(jobs)!=100: raise RuntimeError(f'Expected 100 matched architecture comparisons; found {len(jobs)}')
    say(f'Inventory complete: {len(jobs)} architecture comparisons; {N_BOOTSTRAP} group resamples each')
    started=time.monotonic()
    for i,(seed,held,strategy,lead,refroot,candroot) in enumerate(jobs,1):
        relation=f'architecture/seed{seed}/{slug(held)}/{slug(strategy)}/lead{lead}'
        remote=PREFIX+'/'+relation
        ref=get(refroot+f'/predictions/test_{lead}.npz',WORK/'inputs'/refroot/f'test_{lead}.npz')
        cand=get(candroot+f'/predictions/test_{lead}.npz',WORK/'inputs'/candroot/f'test_{lead}.npz')
        inputs=[sha(ref),sha(cand)]
        expected=dict(commit=COMMIT,kind='architecture',experiment_seed=seed,holdout=held,
                      strategy=strategy,lead_count=lead,n_bootstrap=N_BOOTSTRAP,bootstrap_seed=BOOT_SEED)
        if verify_done(remote,inputs,expected):
            say(f'{i}/{len(jobs)} SKIP VERIFIED COMPLETE {relation}')
            continue
        # Work in a fresh local output directory. No existing remote objects overwritten.
        out=WORK/'outputs'/relation
        if out.exists():
            quarantine=WORK/'quarantine'/str(os.getpid())/relation
            quarantine.parent.mkdir(parents=True,exist_ok=True)
            out.rename(quarantine)
            say('Quarantined prior unsealed local output at '+str(quarantine))
        result=paired_bootstrap(ref,cand,kind='architecture',seed=BOOT_SEED,n_bootstrap=N_BOOTSTRAP,alpha=.05)
        write_bootstrap(result,out)
        files={filename:put(out/filename,remote+'/'+filename) for filename in ('bootstrap.csv','bootstrap.json')}
        marker=dict(expected,input_sha256=inputs,files=files,worker_source_sha256=source_sha,completed_utc=stamp())
        put_json(marker,remote+'/COMPLETE.json')
        macro=[r for r in result['rows'] if r['diagnosis']=='macro' and r['metric']=='auroc']
        if len(macro)!=1: raise RuntimeError('Missing macro AUROC row in bootstrap result')
        row=macro[0]
        elapsed=(time.monotonic()-started)/60
        say(f'{i}/{len(jobs)} COMMITTED {relation}; Transformer − ResCNN macro AUROC = {row["delta"]:+.4f}; '
            f'95% CI [{row["delta_ci_low"]:+.4f}, {row["delta_ci_high"]:+.4f}]; elapsed {elapsed:.1f} min')
    say(f'ALL {len(jobs)} ARCHITECTURE COMPARISONS VERIFIED COMPLETE')

if __name__=='__main__':
    try: main()
    except Exception:
        traceback.print_exc()
        raise
