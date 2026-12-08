"""CPU B: paired held-out prediction disagreement and error overlap.
Aggregate output only; immutable per-pair GCS commits; never fit thresholds on test.
"""
from __future__ import annotations
import csv, hashlib, json, os, subprocess, sys, traceback
from datetime import datetime, timezone
from pathlib import Path
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from google.cloud import storage

REPO=Path('/content/Shift-Happens')
sys.path.insert(0,str(REPO))
from src.evaluation.results import load_predictions, align_predictions, _rotation, sha256_file
from src.evaluation.metrics import compute_metrics
from src.data.splits import label_columns

BUCKET='shift-happens-514706-data'
COMMIT='4d64b1cdd2910f1da7f99a583e31c8d15929b2ac'
PREFIX='extensions/cpu_analysis_v5/prediction_disagreement_v1'
WORK=Path('/content/shift_cpu_b_disagreement')
LEADS=(12,6,4,3,2)
DATASETS=('PTB-XL','Georgia','Chapman-Shaoxing','Ningbo')
STRATEGIES=('standard','structured_lead_dropout')
CLIENT=storage.Client()
B=CLIENT.bucket(BUCKET)
WORK.mkdir(parents=True,exist_ok=True)

def ts():return datetime.now(timezone.utc).isoformat()
def log(s):print(f'[{ts()}] {s}',flush=True)
def slug(s):return s.lower().replace('-','').replace(' ','_')
def sha(p):return sha256_file(p)
def download(name):
    local=WORK/'inputs'/name
    if local.is_file():
        return local
    obj=B.blob(name)
    obj.reload()  # Raise if required original file is missing.
    local.parent.mkdir(parents=True,exist_ok=True)
    temp=local.with_name(local.name+'.partial')
    temp.unlink(missing_ok=True)
    try:
        obj.download_to_filename(str(temp),timeout=900)
        if obj.metadata and obj.metadata.get('sha256') and sha(temp)!=obj.metadata['sha256']:
            raise RuntimeError('Source SHA256 mismatch: '+name)
        os.replace(temp,local)
    finally:temp.unlink(missing_ok=True)
    return local

def upload_immutable(path,name):
    path=Path(path);digest=sha(path)
    obj=B.blob(name)
    if obj.exists():
        obj.reload()
        if obj.metadata is None or obj.metadata.get('sha256')!=digest or obj.size!=path.stat().st_size:
            raise RuntimeError('Existing GCS output differs: '+name)
        return digest
    obj.metadata={'sha256':digest}
    try:obj.upload_from_filename(str(path),if_generation_match=0,timeout=900)
    except Exception:
        obj.reload()
        if not obj.metadata or obj.metadata.get('sha256')!=digest or obj.size!=path.stat().st_size:raise
    obj.reload()
    if not obj.metadata or obj.metadata.get('sha256')!=digest or obj.size!=path.stat().st_size:
        raise RuntimeError('Output verification failed: '+name)
    return digest

def complete(remote,expected):
    marker=B.blob(remote+'/COMPLETE.json')
    if not marker.exists():return False
    data=json.loads(marker.download_as_text())
    for k,v in expected.items():
        if data.get(k)!=v:raise RuntimeError('Existing completion metadata differs: '+remote+' '+k)
    for filename,digest in data.get('files',{}).items():
        obj=B.blob(remote+'/'+filename);obj.reload()
        if not obj.metadata or obj.metadata.get('sha256')!=digest:
            raise RuntimeError('Saved completion missing file/hash: '+obj.name)
    if set(data.get('files',{}))!={'overlap.csv','provenance.json'}:
        raise RuntimeError('Incomplete saved marker: '+remote)
    return True

def discover():
    roots={}
    for prefix in ('production/','replication/'):
        for o in CLIENT.list_blobs(BUCKET,prefix=prefix):
            if not o.name.endswith('/predictions/test_2.npz'):continue
            root=o.name.removesuffix('/predictions/test_2.npz')
            data=load_predictions(download(o.name))
            exp=data['metadata']['experiment']
            key=(exp['seed'],exp['held_out_dataset'],exp['architecture'],exp['training_strategy'])
            if data['metadata']['split']!='test' or data['metadata']['lead_count']!=2 or exp['smoke'] or key in roots:
                raise RuntimeError('Unexpected inventory entry: '+repr(key))
            if exp['seed'] not in (42,43,44) or key[1] not in DATASETS or key[2] not in ('rescnn','waveform_transformer') or key[3] not in STRATEGIES:
                raise RuntimeError('Unexpected frozen run identity: '+repr(key))
            roots[key]=root
    if len(roots)!=40:raise RuntimeError(f'Expected 40 frozen runs, found {len(roots)}')
    jobs=[]
    for seed in (42,43,44):
        for held in DATASETS:
            for strategy in STRATEGIES:
                left=roots.get((seed,held,'rescnn',strategy))
                right=roots.get((seed,held,'waveform_transformer',strategy))
                if (left is None)!=(right is None):raise RuntimeError('Unmatched models: '+repr((seed,held,strategy)))
                if left is not None:
                    jobs.extend((seed,held,strategy,lead,left,right) for lead in LEADS)
    if len(jobs)!=100:raise RuntimeError('Expected 100 matched architecture/lead comparisons')
    return jobs

def get_run(root,lead):
    # The original per-lead threshold policy was frozen before the test analysis.
    evaluation=download(root+'/evaluation/evaluation.json')
    provenance=json.loads(evaluation.read_text())
    pred_path=download(root+f'/predictions/test_{lead}.npz')
    pred=load_predictions(pred_path)
    exp=pred['metadata']['experiment']
    if provenance.get('threshold_policy')!='per-lead' or provenance.get('experiment')!=exp:
        raise RuntimeError('Frozen evaluation/prediction provenance mismatch: '+root)
    if pred['metadata']['split']!='test' or pred['metadata']['lead_count']!=lead:
        raise RuntimeError('Incorrect saved test bundle: '+str(pred_path))
    thresholds=np.asarray(provenance['thresholds'][str(lead)],dtype=float)
    names=label_columns()
    if thresholds.shape!=(len(names),) or not np.isfinite(thresholds).all() or ((thresholds<0)|(thresholds>1)).any():
        raise RuntimeError('Invalid frozen validation-derived thresholds: '+root)
    return pred,thresholds,{str(pred_path.relative_to(WORK/'inputs')):sha(pred_path),
                            str(evaluation.relative_to(WORK/'inputs')):sha(evaluation)}

def overlap_rows(seed,held,strategy,lead,leftroot,rightroot):
    a,ta,hash_a=get_run(leftroot,lead)
    b,tb,hash_b=get_run(rightroot,lead)
    exp_a=a['metadata']['experiment'];exp_b=b['metadata']['experiment']
    for key in ('seed','held_out_dataset','training_strategy','smoke'):
        if exp_a[key]!=exp_b[key]:raise RuntimeError('Cross-model metadata mismatch: '+key)
    if (exp_a['architecture'],exp_b['architecture'])!=('rescnn','waveform_transformer'):
        raise RuntimeError('Wrong architecture ordering')
    if (exp_a['seed'],exp_a['held_out_dataset'],exp_a['training_strategy'])!=(seed,held,strategy):
        raise RuntimeError('Unexpected comparison key')
    manifest=_rotation(exp_a)  # Authoritative frozen held-out records, masks, labels.
    aa=align_predictions(a,manifest);bb=align_predictions(b,manifest)
    if not np.array_equal(aa['record_key'],bb['record_key']) or not np.array_equal(aa['label_mask'],bb['label_mask']):
        raise RuntimeError('Held-out record or mask mismatch')
    m=aa['label_mask'];y=aa['y_true']; pa=aa['y_prob'];pb=bb['y_prob']
    if not np.array_equal(y[m],bb['y_true'][m]):raise RuntimeError('Target label mismatch')
    if not np.isfinite(pa).all() or not np.isfinite(pb).all():raise RuntimeError('Nonfinite probabilities')
    # Confirm frozen threshold scores are valid before computing disagreement.
    pred_a=pa>=ta;pred_b=pb>=tb
    err_a=pred_a!=y;err_b=pred_b!=y
    rows=[];names=label_columns()
    def summarize(index,diagnosis):
        observed=m[:,index] if isinstance(index,int) else m
        target=y[:,index][observed] if isinstance(index,int) else y[observed]
        ref=pred_a[:,index][observed] if isinstance(index,int) else pred_a[observed]
        cand=pred_b[:,index][observed] if isinstance(index,int) else pred_b[observed]
        pr=pa[:,index][observed] if isinstance(index,int) else pa[observed]
        pc=pb[:,index][observed] if isinstance(index,int) else pb[observed]
        ea=ref!=target;eb=cand!=target
        both_correct=int((~ea & ~eb).sum());both_wrong=int((ea & eb).sum())
        rescnn_only=int((ea & ~eb).sum());transformer_only=int((~ea & eb).sum())
        n=int(target.size)
        assert n==both_correct+both_wrong+rescnn_only+transformer_only
        ref_fp=int((ref & (target==0)).sum());ref_fn=int((~ref & (target==1)).sum())
        cand_fp=int((cand & (target==0)).sum());cand_fn=int((~cand & (target==1)).sum())
        return dict(seed=seed,held_out_dataset=held,training_strategy=strategy,lead_count=lead,
            diagnosis=diagnosis,n_observed=n,n_positive=int(target.sum()),n_negative=int((target==0).sum()),
            both_correct=both_correct,both_wrong=both_wrong,
            rescnn_wrong_only=rescnn_only,transformer_wrong_only=transformer_only,
            n_disagree=rescnn_only+transformer_only,
            disagreement_rate=(rescnn_only+transformer_only)/n if n else float('nan'),
            both_wrong_rate=both_wrong/n if n else float('nan'),
            rescnn_error_rate=(both_wrong+rescnn_only)/n if n else float('nan'),
            transformer_error_rate=(both_wrong+transformer_only)/n if n else float('nan'),
            rescnn_fp=ref_fp,rescnn_fn=ref_fn,transformer_fp=cand_fp,transformer_fn=cand_fn,
            shared_fp=int((ref & cand & (target==0)).sum()),
            shared_fn=int((~ref & ~cand & (target==1)).sum()),
            mean_abs_probability_gap=float(np.mean(np.abs(pr-pc))) if n else float('nan'))
    for j,name in enumerate(names):rows.append(summarize(j,name))
    rows.append(summarize(None,'micro_observed_labels'))
    return rows,{**hash_a,**hash_b},{'ref':exp_a,'candidate':exp_b},len(aa['record_key'])

def main():
    actual=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    if actual!=COMMIT:raise RuntimeError('Wrong frozen source commit')
    jobs=discover();log(f'Validated 40 frozen runs; planned {len(jobs)} matched disagreement comparisons')
    operator_hash=sha(Path(__file__))
    for i,(seed,held,strategy,lead,leftroot,rightroot) in enumerate(jobs,1):
        relation=f'seed{seed}/{slug(held)}/{slug(strategy)}/lead{lead}'
        remote=PREFIX+'/'+relation
        expected=dict(version=1,source_commit=COMMIT,reference=leftroot,candidate=rightroot,
                      seed=seed,held_out_dataset=held,strategy=strategy,lead_count=lead)
        if complete(remote,expected):
            log(f'{i}/100 SKIP VERIFIED COMPLETE {relation}');continue
        rows,input_hashes,experiments,n_records=overlap_rows(seed,held,strategy,lead,leftroot,rightroot)
        output=WORK/'output'/relation;output.mkdir(parents=True,exist_ok=True)
        summary=output/'overlap.csv'
        with summary.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        metadata=dict(expected,inputs_sha256=input_hashes,experiments=experiments,
                      n_test_records=n_records,labels=label_columns(),
                      reference_role='rescnn',candidate_role='waveform_transformer',
                      threshold_source='frozen per-lead validation-derived evaluation.json, not fitted on test',
                      target_source='authoritative held-out rotation manifest',
                      scope='aggregate observed label errors; no patient-level identifiers written',
                      limitation='descriptive overlap for fixed models; no statistical CI or causal conclusion')
        info=output/'provenance.json';info.write_text(json.dumps(metadata,indent=2,sort_keys=True,allow_nan=False)+'\n')
        hashes={file:upload_immutable(output/file,remote+'/'+file) for file in ('overlap.csv','provenance.json')}
        marker=output/'COMPLETE.json';marker.write_text(json.dumps(dict(expected,files=hashes,
            worker_sha256=operator_hash,completed_utc=ts()),indent=2,sort_keys=True)+'\n')
        upload_immutable(marker,remote+'/COMPLETE.json')
        log(f'{i}/100 COMMITTED {relation}; {n_records} matched test records')
    log('DONE: 100/100 paired prediction disagreement comparisons committed')

if __name__=='__main__':
    try:main()
    except BaseException:
        traceback.print_exc();sys.exit(1)
