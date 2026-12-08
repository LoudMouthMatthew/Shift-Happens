"""CPU B: frozen validation threshold-policy sensitivity; independent from CPU A.
Do not modify this operator during a run. CPU-only, per-experiment durable GCS writes.
"""
import csv, hashlib, io, json, os, sys, tempfile, traceback
from datetime import datetime, timezone
from pathlib import Path

for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
import numpy as np
import pandas as pd
from google.cloud import storage

REPO=Path('/content/Shift-Happens')
sys.path.insert(0,str(REPO))
from src.evaluation.results import (load_predictions, evaluate_files,
                                    LEAD_COUNTS, sha256_file)
from src.data.splits import label_columns

BUCKET='shift-happens-514706-data'
COMMIT='4d64b1cdd2910f1da7f99a583e31c8d15929b2ac'
ROOT='extensions/cpu_analysis_v3/threshold_sensitivity_v1'
WORK=Path('/content/shift_cpu_b')
B=storage.Client().bucket(BUCKET)
CLIENT=storage.Client()
LEADS=(12,6,4,3,2)
EXPECTED_SEEDS={42,43,44}
DATASETS={'PTB-XL','Georgia','Chapman-Shaoxing','Ningbo'}
ARCHS={'rescnn','waveform_transformer'}
STRATEGIES={'standard','structured_lead_dropout'}


def ts():return datetime.now(timezone.utc).isoformat()
def log(s):print(f'[{ts()}] {s}',flush=True)
def sha(path):return sha256_file(path)
def gsobj(name):return B.blob(name)
def download(name,local):
    local=Path(local)
    local.parent.mkdir(parents=True,exist_ok=True)
    obj=gsobj(name)
    if not obj.exists():raise RuntimeError('Missing source object: gs://'+BUCKET+'/'+name)
    obj.reload()
    if local.exists():
        check=sha(local)
        if obj.metadata and obj.metadata.get('sha256') and obj.metadata['sha256']!=check:
            raise RuntimeError('Cached file SHA mismatches GCS metadata: '+name)
        return local
    tmp=local.with_name(local.name+'.downloading')
    tmp.unlink(missing_ok=True)
    obj.download_to_filename(str(tmp),timeout=900)
    computed=sha(tmp)
    if obj.metadata and obj.metadata.get('sha256') and computed!=obj.metadata['sha256']:
        tmp.unlink(missing_ok=True)
        raise RuntimeError('Download SHA mismatch: '+name)
    os.replace(tmp,local)
    return local


def create_immutable(local,name):
    local=Path(local)
    checksum=sha(local)
    obj=gsobj(name)
    if obj.exists():
        obj.reload()
        if not obj.metadata or obj.metadata.get('sha256')!=checksum:
            raise RuntimeError('Existing GCS output differs: '+name)
        return checksum
    obj.metadata={'sha256':checksum}
    try:
        obj.upload_from_filename(str(local),if_generation_match=0,timeout=900)
    except Exception:
        obj.reload()
        if not obj.metadata or obj.metadata.get('sha256')!=checksum:
            raise
    obj.reload()
    if not obj.metadata or obj.metadata.get('sha256')!=checksum or obj.size!=local.stat().st_size:
        raise RuntimeError('Unverified GCS upload: '+name)
    return checksum


def json_local(path,value):
    Path(path).write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n')


def complete_valid(remote):
    blob=gsobj(remote+'/COMPLETE.json')
    if not blob.exists():return False
    marker=json.loads(blob.download_as_text())
    if marker.get('source_commit')!=COMMIT or marker.get('version')!=1:
        raise RuntimeError('Incompatible completion marker: '+remote)
    files=marker.get('files')
    if not isinstance(files,dict) or set(files)!={'per_lead_results.csv','shared_12_results.csv',
                                                  'sensitivity.csv','provenance.json'}:
        raise RuntimeError('Wrong completion inventory: '+remote)
    for fname,check in files.items():
        obj=gsobj(remote+'/'+fname)
        obj.reload()
        if not obj.metadata or obj.metadata.get('sha256')!=check:
            raise RuntimeError('Incomplete or altered committed object: '+obj.name)
    return True


def discover():
    candidates=[]
    for prefix in ('production/','replication/'):
        candidates.extend(obj.name for obj in CLIENT.list_blobs(BUCKET,prefix=prefix)
                          if obj.name.endswith('/predictions/test_2.npz'))
    if len(candidates)!=40:
        raise RuntimeError(f'Expected 40 original/replication runs, found {len(candidates)}; aborting')
    mapping={}
    for i,keypath in enumerate(sorted(candidates),1):
        root=keypath.removesuffix('/predictions/test_2.npz')
        p=load_predictions(download(keypath,WORK/'inputs'/root/'test_2.npz'))
        exp=p['metadata']['experiment']
        key=(exp['seed'],exp['held_out_dataset'],exp['architecture'],exp['training_strategy'])
        if (p['metadata']['split']!='test' or p['metadata']['lead_count']!=2 or exp['smoke']
            or key[0] not in EXPECTED_SEEDS or key[1] not in DATASETS
            or key[2] not in ARCHS or key[3] not in STRATEGIES or key in mapping):
            raise RuntimeError('Unexpected or duplicate frozen run: '+repr(key))
        mapping[key]=root
        if i%10==0:log(f'Validated frozen inventory {i}/40')
    if len(mapping)!=40:raise RuntimeError('Missing frozen scientific identities')
    return mapping


def metrics_frame(path):
    frame=pd.read_csv(path)
    needed={'diagnosis','metric','lead_count','value'}
    if not needed.issubset(frame.columns):raise RuntimeError('Unrecognized evaluation output')
    frame=frame[frame.metric=='f1'].copy()
    if frame.duplicated(['diagnosis','lead_count']).any():
        raise RuntimeError('Duplicate F1 rows')
    return frame


def policy_comparison(root,key):
    seed,held,arch,strategy=key
    remote=f'{ROOT}/seed{seed}/{held.lower().replace("-", "").replace(" ", "")}/{arch}_{strategy}'
    if complete_valid(remote):
        log('SKIP VERIFIED COMPLETE: '+repr(key));return True
    base=WORK/'inputs'/root
    predpaths=[]
    exp_identity=None
    source_hashes={}
    for lead in LEADS:
        for split in ('val','test'):
            name=f'{root}/predictions/{split}_{lead}.npz'
            p=download(name,base/f'{split}_{lead}.npz')
            data=load_predictions(p)
            meta=data['metadata']
            if meta['split']!=split or meta['lead_count']!=lead:
                raise RuntimeError('Bad split/lead metadata: '+name)
            if exp_identity is None:exp_identity=meta['experiment']
            if meta['experiment']!=exp_identity:
                raise RuntimeError('Mixed checkpoints/configs: '+root)
            source_hashes[name]=sha(p)
            predpaths.append(p)
    if tuple(exp_identity[k] for k in ('seed','held_out_dataset','architecture','training_strategy'))!=key or exp_identity['smoke']:
        raise RuntimeError('Experiment identities inconsistent: '+root)

    frozen_name=f'{root}/evaluation/evaluation.json'
    frozen_path=download(frozen_name,base/'frozen_evaluation.json')
    frozen=json.loads(frozen_path.read_text())
    source_hashes[frozen_name]=sha(frozen_path)
    if frozen.get('experiment')!=exp_identity or frozen.get('threshold_policy')!='per-lead':
        raise RuntimeError('Frozen primary threshold policy/provenance mismatch: '+root)

    # Both policies call the repository's official evaluator, which checks
    # authoritative held-out manifests and alignment, and fits on VAL only.
    outbase=WORK/'evaluation'/root
    per=outbase/'per_lead';shared=outbase/'shared_12'
    if not per.exists():evaluate_files(predpaths,per,threshold_policy='per-lead')
    if not shared.exists():evaluate_files(predpaths,shared,threshold_policy='shared-12')
    computed_per=json.loads((per/'evaluation.json').read_text())
    computed_shared=json.loads((shared/'evaluation.json').read_text())
    if computed_per['thresholds']!=frozen['thresholds']:
        raise RuntimeError('Recomputed validation cutoffs differ from frozen primary: '+root)
    if computed_per['experiment']!=frozen['experiment'] or computed_shared['experiment']!=frozen['experiment']:
        raise RuntimeError('Recomputed evaluation metadata differs: '+root)

    # Check primary F1 metrics against frozen published original results.csv.
    published=f'{root}/evaluation/results.csv'
    published_file=download(published,base/'frozen_results.csv')
    source_hashes[published]=sha(published_file)
    pub=metrics_frame(published_file)
    original=metrics_frame(per/'results.csv')
    cols=['lead_count','diagnosis']
    baseline=original[cols+['value']].merge(pub[cols+['value']],on=cols,how='outer',validate='one_to_one',suffixes=('_recomputed','_published'),indicator=True)
    if len(baseline)!=len(LEADS)*len(label_columns()) or (baseline['_merge']!='both').any():
        raise RuntimeError('Original and recomputed F1 coverage mismatch: '+root)
    ok=np.isclose(baseline.value_recomputed.to_numpy(dtype=float),
                  baseline.value_published.to_numpy(dtype=float),atol=1e-8,rtol=1e-8,equal_nan=True)
    if not bool(ok.all()):
        raise RuntimeError('Original and recomputed primary F1 DIFFER: '+root)

    per_f=metrics_frame(per/'results.csv')
    share_f=metrics_frame(shared/'results.csv')
    paired=per_f[cols+['value']].merge(share_f[cols+['value']],on=cols,how='outer',validate='one_to_one',suffixes=('_per_lead','_shared_12'),indicator=True)
    if len(paired)!=len(LEADS)*len(label_columns()) or (paired['_merge']!='both').any():
        raise RuntimeError('Unexpected cross-policy F1 coverage: '+root)
    paired['delta_per_lead_minus_shared_12']=paired.value_per_lead-paired.value_shared_12
    for k,v in (('seed',seed),('held_out_dataset',held),('architecture',arch),('training_strategy',strategy),('run_root',root)):
        paired[k]=v
    paired=paired.drop(columns=['_merge'])
    # Shared-12 and per-lead are identical at 12 leads.
    twelve=paired[paired.lead_count==12]
    if not np.allclose(twelve.delta_per_lead_minus_shared_12,0,atol=1e-12,equal_nan=True):
        raise RuntimeError('The two policies differ at 12 leads, which is impossible')

    output=WORK/'results'/f'seed{seed}'/held.lower().replace('-','').replace(' ','')/f'{arch}_{strategy}'
    output.mkdir(parents=True,exist_ok=True)
    files={
        'per_lead_results.csv':per/'results.csv',
        'shared_12_results.csv':shared/'results.csv',
        'sensitivity.csv':output/'sensitivity.csv',
        'provenance.json':output/'provenance.json',
    }
    paired.to_csv(files['sensitivity.csv'],index=False,float_format='%.12g')
    json_local(files['provenance.json'],{
        'version':1,'source_commit':COMMIT,'original_run':root,'experiment':exp_identity,
        'input_sha256':source_hashes,'policies':['per-lead','shared-12'],
        'primary_policy':'per-lead','delta_convention':'per-lead minus shared-12',
        'fit_split':'val only','scoring_split':'test only',
        'twelve_lead_sanity':True,'original_primary_f1_verified':True,
        'original_validation_thresholds_verified':True,
        'purpose':'post-hoc sensitivity; not a replacement for the frozen primary evaluation'
    })
    hashes={fname:create_immutable(path,remote+'/'+fname) for fname,path in files.items()}
    marker=output/'COMPLETE.json'
    json_local(marker,{'version':1,'source_commit':COMMIT,'files':hashes,
                       'original_run':root,'completed_utc':ts()})
    create_immutable(marker,remote+'/COMPLETE.json')
    log('COMMITTED: '+repr(key))
    return False


def run():
    import subprocess
    actual=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    if actual!=COMMIT:raise RuntimeError('Wrong repository commit')
    mapping=discover()
    completed=0;skipped=0
    for key,root in sorted(mapping.items()):
        was_done=policy_comparison(root,key)
        completed+=1
        skipped+=int(was_done)
        log(f'PROGRESS {completed}/40 (previously committed {skipped})')
    log('DONE: 40/40 original/replication sensitivity analyses sealed in GCS: '+ROOT)

if __name__=='__main__':
    try:run()
    except BaseException:
        traceback.print_exc()
        sys.exit(1)
