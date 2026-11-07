"""Audit raw ECGs using the prior signal policy plus header checksum exclusions.

No label decisions, patient grouping, near-duplicate retrieval or splits.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import wfdb
from scipy.io import whosmat
from src.data.preprocessing import LEADS, canonical_record
from src.data.preparation_io import (portable_error, read_csv, relative_path,
                                     sha256_file, unique_rows, write_csv, write_json)

def longest_constant_seconds(x, fs):
    maximum = 0
    for j in range(x.shape[1]):
        # Constant runs of identical recorded values; NaNs break runs.
        equal = np.isfinite(x[1:,j]) & np.isfinite(x[:-1,j]) & (x[1:,j] == x[:-1,j])
        edges = np.diff(np.r_[False,equal,False].astype(np.int8))
        starts, ends = np.where(edges==1)[0], np.where(edges==-1)[0]
        if len(starts):
            maximum = max(maximum, int((ends-starts).max())+1)
    return maximum/fs


def inspect_record(row, data_root, config):
    result = dict(dataset=row['dataset'], record_id=row['record_id'], relative_header=row['relative_header'],
        read_ok=0, error='', fs='', n_samples='', duration_seconds='', nonfinite_fraction='',
        flat_leads='', max_abs_mV='', max_constant_seconds='', saturation_fraction='',
        baseline_range_mV='', high_frequency_ratio='', quality_flags='', exclusion_reasons='',
        signal_eligible=0, physical_sha256='', min_by_lead_mV='', max_by_lead_mV='',
        std_by_lead_mV='', zero_fraction_by_lead='', nonfinite_fraction_by_lead='',
        saturation_fraction_by_lead='', adc_gains='', baselines='', checksum_mismatch_leads='')
    reasons, flags = [], []
    try:
        relative = relative_path(row['relative_header'])
        path = (Path(data_root)/relative).resolve()
        if not path.is_relative_to(Path(data_root).resolve()):
            raise ValueError('Header outside data root')
        header = wfdb.rdheader(str(path.with_suffix('')))
        rec,x = canonical_record(row['relative_header'],data_root,digital=True)
        names=set(header.file_name)
        if len(names)!=1:
            raise ValueError('Expected one shared matrix signal file')
        signal=(path.parent/relative_path(next(iter(names)))).resolve()
        if not signal.is_relative_to(Path(data_root).resolve()):
            raise ValueError('Signal outside data root')
        actual=next((shape for name,shape,dtype in whosmat(signal) if name=='val'),None)
        if actual!=(header.n_sig,header.sig_len):
            raise ValueError('MATLAB matrix/header shape mismatch')
        fs = float(rec.fs)
        if fs != config['sample_rate_hz']:
            reasons.append('sampling_rate_not_500')
        if not config['minimum_duration_seconds']*fs <= len(x) <= config['duration_seconds']*fs:
            reasons.append('duration_outside_5_to_10_seconds')
        # Explicit conversion independently matches WFDB p_signal (checked in tests).
        order = [rec.sig_name.index(n) for n in LEADS]
        gains = np.asarray(rec.adc_gain,dtype=float)[order]
        baselines = np.asarray(rec.baseline,dtype=float)[order]
        factors = np.array([{'mv':1.,'uv':.001,'µv':.001,'v':1000.}[rec.units[i].lower()] for i in order])
        if set(str(rec.fmt[i]) for i in order) != {'16'}:
            raise ValueError('Audit saturation/missing sentinel rules require WFDB fmt 16')
        if any(value is None for value in header.checksum):
            raise ValueError('Missing header checksum')
        expected=np.asarray(header.checksum,dtype=np.int64)[order]%65536
        actual=x.sum(axis=0,dtype=np.int64)%65536
        bad=np.flatnonzero(actual!=expected)
        result['checksum_mismatch_leads']='|'.join(LEADS[i] for i in bad)
        if len(bad):
            reasons.append('header_checksum_mismatch')
        missing = x == -32768
        saturated = ((x == 32767) | (x == -32767)) & ~missing
        y = (x.astype(np.float64)-baselines)/gains*factors
        y[missing] = np.nan
        finite = np.isfinite(y)
        result.update(read_ok=1, fs=fs, n_samples=len(y), duration_seconds=len(y)/fs,
            nonfinite_fraction=float((~finite).mean()), saturation_fraction=float(saturated.mean()),
            adc_gains=json.dumps(gains.tolist()), baselines=json.dumps(baselines.tolist()))
        if not finite.all():
            reasons.append('nonfinite_signal')
        safe = np.where(finite,y,np.nan)
        with np.errstate(invalid='ignore'):
            std = np.nanstd(safe,axis=0)
            flat = ~finite.any(axis=0) | (std < config['flat_std_threshold_mV'])
            maximum = float(np.nanmax(np.abs(safe))) if finite.any() else None
            minima = np.nanmin(safe,axis=0)
            maxima = np.nanmax(safe,axis=0)
        if flat.any():
            reasons.append('flat_lead')
        if (saturated.mean(axis=0) >= config['severe_saturation_fraction_exclude']).any():
            reasons.append('severe_adc_saturation')
        if saturated.any() and (saturated.mean(axis=0)>=config['saturation_fraction_flag']).any():
            flags.append('adc_saturation')
        if maximum is not None and maximum>config['extreme_amplitude_mV_flag']:
            flags.append('extreme_amplitude')
        longest = longest_constant_seconds(y,fs)
        if longest >= config['long_flat_segment_seconds_flag']:
            flags.append('long_constant_segment')
        baseline_range, hf_ratio = None, None
        if finite.all():
            win = max(1,int(fs*.5))
            means = y[:len(y)//win*win].reshape(-1,win,12).mean(axis=1)
            baseline_range = float(np.ptp(means,axis=0).max())
            hf_ratio = float((np.std(np.diff(y,axis=0),axis=0)/(np.std(y,axis=0)+1e-8)).max())
            if baseline_range>config['baseline_range_mV_flag']:
                flags.append('baseline_variation')
            if hf_ratio>config['high_frequency_ratio_flag']:
                flags.append('high_frequency_variation')
            # Exact physical data hash, canonical names/order, 1 nV precision.
            canonical = np.rint(y*1e6).astype('<i8')
            digest = hashlib.sha256(f'{fs}|{canonical.shape}|'.encode()+canonical.tobytes()).hexdigest()
            result['physical_sha256'] = digest
        def numbers(a):
            return json.dumps([float(v) if np.isfinite(v) else None for v in a])
        result.update(flat_leads='|'.join(np.array(LEADS)[flat]), max_abs_mV=maximum,
            max_constant_seconds=longest, baseline_range_mV=baseline_range, high_frequency_ratio=hf_ratio,
            min_by_lead_mV=numbers(minima), max_by_lead_mV=numbers(maxima), std_by_lead_mV=numbers(std),
            zero_fraction_by_lead=numbers((y==0).mean(axis=0)), nonfinite_fraction_by_lead=numbers((~finite).mean(axis=0)),
            saturation_fraction_by_lead=numbers(saturated.mean(axis=0)),
            )
    except Exception as exc:
        result['error'] = portable_error(exc,data_root)
        reasons.append('decode_or_structure_failure')
    result.update(quality_flags='|'.join(flags),exclusion_reasons='|'.join(sorted(set(reasons))), signal_eligible=int(not reasons))
    return result


def audit_data(data_root, work_dir, workers=4, config_path=None):
    if workers < 1:
        raise ValueError('workers must be positive')
    work=Path(work_dir)
    config_path=Path(config_path) if config_path else Path(__file__).resolve().parents[1]/'configs/audit.json'
    config=json.loads(config_path.read_text())
    rows=read_csv(work/'ecg_metadata_all.csv')
    unique_rows(rows,'metadata')
    start=time.monotonic()
    ordered=[]
    inspect=partial(inspect_record,data_root=data_root,config=config)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,result in enumerate(pool.map(inspect,rows),1):
            ordered.append(result)
            if i%5000==0 or i==len(rows):
                print(f'Audited {i}/{len(rows)} recordings',flush=True)
    write_csv(work/'signal_quality_all.csv',ordered)
    summaries=[]
    for dataset in dict.fromkeys(r['dataset'] for r in ordered):
        group=[r for r in ordered if r['dataset']==dataset]
        summaries.append(dict(dataset=dataset,records=len(group),read_ok=sum(r['read_ok'] for r in group),
            eligible=sum(r['signal_eligible'] for r in group),excluded=sum(not r['signal_eligible'] for r in group),
            exclusion_reason_counts=dict(Counter(s for r in group for s in r['exclusion_reasons'].split('|') if s)),
            flag_counts=dict(Counter(s for r in group for s in r['quality_flags'].split('|') if s))))
    write_json(work/'signal_quality_summary.json',dict(total_records=len(ordered),
        eligible=sum(r['signal_eligible'] for r in ordered),datasets=summaries,
        config=config,metadata_sha256=sha256_file(work/'ecg_metadata_all.csv'),
        audit_code_sha256=sha256_file(Path(__file__)),runtime_seconds=time.monotonic()-start,
        checksum_exclusions=[dict(dataset=r['dataset'],record_id=r['record_id'],
          leads=r['checksum_mismatch_leads']) for r in ordered if r['checksum_mismatch_leads']]))
    return ordered


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',required=True,type=Path)
    parser.add_argument('--work-dir',required=True,type=Path)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--config',type=Path)
    args=parser.parse_args()
    audit_data(args.data_root,args.work_dir,args.workers,args.config)


if __name__=='__main__':
    main()
