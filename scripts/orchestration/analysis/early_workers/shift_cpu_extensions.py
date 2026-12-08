"""Shift-Happens CPU-only post-hoc calibration and diagnosis analysis.
Read frozen prediction bundles from GCS; write ONLY to extensions/cpu_analysis_v2.
No models are trained and no threshold is selected using held-out test labels.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score
from google.cloud import storage

sys.path.insert(0, '/content')
import shift_cpu_jobs as prior
from src.data.splits import label_columns
from src.evaluation.results import load_predictions, align_predictions, _rotation

BUCKET=prior.BUCKET
B=prior.B
ROOT='extensions/cpu_analysis_v2'
OUT=Path('/content/shift_cpu_v2')
OUT.mkdir(parents=True,exist_ok=True)
LEADS=(12,6,4,3,2)
LABELS=label_columns()


def say(message):prior.say(message)
def digest(path):return prior.digest(path)

def ci_check_remote(prefix, files):
    marker=prefix+'/COMPLETE.json'
    if not prior.gexists(marker):return False
    data=json.loads(prior.gblob(marker).download_as_text())
    if data.get('commit')!=prior.COMMIT or data.get('status')!='complete':
        raise RuntimeError('Incompatible completion marker: '+marker)
    if set(data.get('files',{}))!=set(files):
        raise RuntimeError('Unexpected file inventory in '+marker)
    for name, sha in data['files'].items():
        obj=prior.gblob(prefix+'/'+name)
        obj.reload()
        if not obj.metadata or obj.metadata.get('sha256')!=sha or obj.size is None:
            raise RuntimeError('Unverifiable result object: '+obj.name)
    return True


def upload_bundle(directory, remote, names, provenance):
    hashes={name:digest(directory/name) for name in names}
    # Immutable files before completion marker. An existing different version fails.
    for name,sha in hashes.items():
        prior.put_file(directory/name,remote+'/'+name,expected=sha)
    prior.put_json(dict(status='complete',commit=prior.COMMIT,files=hashes,
                       provenance=provenance,completed_utc=prior.stamp()),
                   remote+'/COMPLETE.json',immutable=True)


def load_run_test(root,lead,frame):
    path=prior.WORK/'bootstrap_inputs'/root/f'test_{lead}.npz'
    # The old operator may have cached the file during bootstrap. Verify its
    # identity and coverage against the authoritative source manifest below.
    if not path.exists():prior.get_file(root+f'/predictions/test_{lead}.npz',path)
    pred=load_predictions(path)
    if pred['metadata']['split']!='test' or pred['metadata']['lead_count']!=lead:
        raise RuntimeError(f'Wrong split/lead: {root}, {lead}')
    return align_predictions(pred,frame),pred['metadata']['experiment']


def read_original_evaluation(root, experiment):
    path=prior.WORK/'posthoc_inputs'/root/'evaluation.json'
    if not path.exists():prior.get_file(root+'/evaluation/evaluation.json',path)
    meta=json.loads(path.read_text())
    if meta.get('experiment')!=experiment or meta.get('threshold_policy')!='per-lead':
        raise RuntimeError('Frozen evaluation provenance or threshold policy mismatch: '+root)
    cutoffs=meta.get('thresholds')
    if not isinstance(cutoffs,dict) or set(cutoffs)!=set(map(str,LEADS)):
        raise RuntimeError('Frozen per-lead validation thresholds missing: '+root)
    for v in cutoffs.values():
        a=np.asarray(v,dtype=float)
        if a.shape!=(len(LABELS),) or not np.isfinite(a).all() or ((a<0)|(a>1)).any():
            raise RuntimeError('Invalid stored thresholds: '+root)
    return meta


def diagnostic_rows(root, lead, aligned, exp, eval_meta, bins=10):
    y=aligned['y_true']; p=aligned['y_prob']; m=aligned['label_mask']
    if y.shape!=p.shape or m.shape!=p.shape or y.shape[1]!=len(LABELS):
        raise RuntimeError('Bad aligned prediction arrays: '+root)
    # Validation-derived cutoffs are reused unchanged. No test-label fitting.
    thresholds=np.asarray(eval_meta['thresholds'][str(lead)],dtype=float)
    base={key:exp[key] for key in ('architecture','training_strategy','held_out_dataset','seed','smoke','checkpoint_sha256','config_sha256')}
    base.update(run_root=root,lead_count=lead,evaluation_split='test')
    metrics=[]; reliability=[]
    for j,label in enumerate(LABELS):
        yy=np.asarray(y[m[:,j],j],dtype=int)
        pp=np.asarray(p[m[:,j],j],dtype=float)
        if not len(yy) or not np.isfinite(pp).all() or ((pp<0)|(pp>1)).any():
            raise RuntimeError(f'No valid observed labels for {root}/{lead}/{label}')
        n=len(yy); pos=int(yy.sum()); neg=n-pos
        brier=float(np.mean((pp-yy)**2))
        logloss=float(-np.mean(yy*np.log(np.clip(pp,1e-12,1))+(1-yy)*np.log(np.clip(1-pp,1e-12,1))))
        f1=float(f1_score(yy,pp>=thresholds[j],zero_division=0))
        auc=float(roc_auc_score(yy,pp)) if pos and neg else float('nan')
        auprc=float(average_precision_score(yy,pp)) if pos and neg else float('nan')
        bidx=np.minimum(np.floor(pp*bins).astype(int),bins-1)
        ece=0.0
        for b in range(bins):
            sel=bidx==b; count=int(sel.sum())
            if count:
                confidence=float(np.mean(pp[sel])); observed=float(np.mean(yy[sel]))
                ece+=(count/n)*abs(confidence-observed)
            else: confidence=float('nan');observed=float('nan')
            reliability.append(dict(**base,diagnosis=label,bin=b,bin_low=b/bins,
               bin_high=(b+1)/bins,n_bin=count,mean_probability=confidence,
               observed_rate=observed,n_observed=n,calibration_bin_count=bins))
        metrics.append(dict(**base,diagnosis=label,n_observed=n,n_positive=pos,
                            n_negative=neg,prevalence=pos/n,brier=brier,
                            log_loss=logloss,ece_10=ece,auroc=auc,auprc=auprc,
                            f1_val_threshold=f1,threshold=float(thresholds[j])))
    macro={key:metrics[0][key] for key in base}
    macro.update(diagnosis='macro',n_observed=sum(x['n_observed'] for x in metrics),
                 n_positive=sum(x['n_positive'] for x in metrics),
                 n_negative=sum(x['n_negative'] for x in metrics),
                 prevalence=float('nan'),threshold=float('nan'))
    for key in ('brier','log_loss','ece_10','auroc','auprc','f1_val_threshold'):
        finite=[x[key] for x in metrics if np.isfinite(x[key])]
        macro[key]=float(np.mean(finite)) if finite else float('nan')
    metrics.append(macro)
    return metrics,reliability


def run():
    prior.verify_environment()
    mapping=prior.boot_inventory('strategy_all_leads')
    if len(mapping)!=40:raise RuntimeError('Expected exactly 40 frozen original/replication runs')
    done=0
    for key in sorted(mapping):
        seed,held,arch,strategy=key
        runroot=mapping[key]
        remote=f'{ROOT}/calibration/seed{seed}/{prior.slug(held)}/{prior.slug(arch)}_{prior.slug(strategy)}'
        names=('diagnosis_metrics.csv','reliability_bins.csv','provenance.json')
        if ci_check_remote(remote,names):
            done+=1;say(f'Calibration {done}/40 SKIP VERIFIED COMPLETE: {key}');continue
        rotation=_rotation(dict(held_out_dataset=held,smoke=False))
        metrics=[];reliability=[];identity=None;eval_meta=None
        for lead in LEADS:
            aligned,exp=load_run_test(runroot,lead,rotation)
            if (exp['seed'],exp['held_out_dataset'],exp['architecture'],exp['training_strategy'])!=key or exp['smoke']:
                raise RuntimeError('Experiment identity mismatch: '+runroot)
            if identity is None:
                identity=exp; eval_meta=read_original_evaluation(runroot,exp)
            elif exp!=identity:
                raise RuntimeError('Mixed checkpoint across leads: '+runroot)
            a,b=diagnostic_rows(runroot,lead,aligned,exp,eval_meta)
            metrics.extend(a);reliability.extend(b)
        if len(metrics)!=5*5 or len(reliability)!=5*4*10:
            raise RuntimeError('Unexpected calibration output coverage')
        folder=OUT/'calibration'/f'seed{seed}'/prior.slug(held)/(prior.slug(arch)+'_'+prior.slug(strategy))
        folder.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(metrics).to_csv(folder/names[0],index=False,float_format='%.12g')
        pd.DataFrame(reliability).to_csv(folder/names[1],index=False,float_format='%.12g')
        provenance=dict(schema_version=1,source_commit=prior.COMMIT,run_root=runroot,
                        experiment=identity,calibration_definition='10 fixed equal-width probability bins, per diagnosis',
                        ece_definition='sum over bins (count/N)*abs(mean predicted probability - observed positive fraction)',
                        brier_definition='mean squared probability error among observed labels',
                        logloss_definition='mean binary log-loss among observed labels; clip probabilities to [1e-12,1-1e-12]',
                        f1_definition='development-validation per-lead thresholds, frozen before test evaluation',
                        sampling='held-out test only; per-label observed mask; descriptive estimates, no CI',
                        fit_on_test=False)
        (folder/names[2]).write_text(json.dumps(provenance,indent=2,sort_keys=True)+'\n')
        upload_bundle(folder,remote,names,dict(run_root=runroot))
        done+=1;say(f'Calibration {done}/40 PASS: {key}')
        prior.put_json(dict(status='running',finished=done,total=40,updated_utc=prior.stamp()),ROOT+'/control/status.json')
    # Pull all exact completed diagnostics back from the committed source of truth.
    frames=[]
    for key in sorted(mapping):
        seed,held,arch,strategy=key
        remote=f'{ROOT}/calibration/seed{seed}/{prior.slug(held)}/{prior.slug(arch)}_{prior.slug(strategy)}'
        names=('diagnosis_metrics.csv','reliability_bins.csv','provenance.json')
        if not ci_check_remote(remote,names):raise RuntimeError('Missing complete diagnostics: '+remote)
        csvpath=OUT/'collected'/f'{seed}_{prior.slug(held)}_{arch}_{strategy}.csv'
        prior.get_file(remote+'/diagnosis_metrics.csv',csvpath)
        frames.append(pd.read_csv(csvpath))
    joined=pd.concat(frames,ignore_index=True)
    if len(joined)!=40*5*5:raise RuntimeError('Summary row count mismatch')
    duplicate_cols=['seed','held_out_dataset','architecture','training_strategy','lead_count','diagnosis']
    if joined.duplicated(duplicate_cols).any():raise RuntimeError('Duplicate result identities')
    macro=joined[joined.diagnosis=='macro'].copy()
    base_cols=['seed','held_out_dataset','architecture','lead_count']
    a=macro[macro.training_strategy=='standard'].set_index(base_cols)
    b=macro[macro.training_strategy=='structured_lead_dropout'].set_index(base_cols)
    if set(a.index)!=set(b.index) or len(a)!=20*5:raise RuntimeError('Unmatched strategy pairs')
    paired=b[['brier','log_loss','ece_10','auroc','auprc','f1_val_threshold']].subtract(
        a[['brier','log_loss','ece_10','auroc','auprc','f1_val_threshold']]).reset_index()
    paired=paired.rename(columns={c:c+'_structured_minus_standard' for c in ('brier','log_loss','ece_10','auroc','auprc','f1_val_threshold')})
    folder=OUT/'summary';folder.mkdir(parents=True,exist_ok=True)
    joined.to_csv(folder/'diagnosis_metrics_all.csv',index=False,float_format='%.12g')
    macro.to_csv(folder/'macro_calibration_all.csv',index=False,float_format='%.12g')
    paired.to_csv(folder/'paired_strategy_deltas.csv',index=False,float_format='%.12g')
    upload_bundle(folder,ROOT+'/summary',('diagnosis_metrics_all.csv','macro_calibration_all.csv','paired_strategy_deltas.csv'),
                  dict(experiments=40,lead_counts=list(LEADS)))
    prior.put_json(dict(status='complete',finished=40,total=40,updated_utc=prior.stamp()),ROOT+'/control/status.json')
    say(f'Calibration + diagnosis COMPLETE: gs://{BUCKET}/{ROOT}/')

if __name__=='__main__':
    try:run()
    except BaseException as e:
        try:prior.put_json(dict(status='FAILED',error=repr(e),updated_utc=prior.stamp()),ROOT+'/control/status.json')
        finally:traceback.print_exc()
        raise
