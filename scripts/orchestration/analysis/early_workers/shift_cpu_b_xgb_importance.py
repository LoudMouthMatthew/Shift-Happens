"""Shift-Happens: XGBoost native gain/total-gain/weight feature importances.

Post-hoc interpretation only. No training, private data upload, or source mutation.
GCS inputs: extensions/cpu_analysis_v1/xgboost/{dataset}/fit/models/model_{lead}/
GCS output: extensions/cpu_analysis_v6/xgboost_importance_v1/{dataset}/lead{lead}/
"""
import csv
import hashlib
import io
import json
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from google.cloud import storage
import xgboost as xgb

BUCKET = 'shift-happens-514706-data'
INPUT = 'extensions/cpu_analysis_v1/xgboost'
OUTPUT = 'extensions/cpu_analysis_v6/xgboost_importance_v1'
DATASETS = ('ptbxl', 'georgia', 'chapmanshaoxing', 'ningbo')
LEADS = (12, 6, 4, 3, 2)
LEAD_NAMES = ('I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6')
STAT_NAMES = ('std', 'rms', 'iqr', 'p05', 'p95', 'mean_abs_diff', 'zero_crossing_rate',
              'power_0p5_5', 'power_5_15', 'power_15_40')
FEATURE_NAMES = [f'{lead}/{stat}' for lead in LEAD_NAMES for stat in STAT_NAMES]
assert len(FEATURE_NAMES) == 120
VERSION = 'xgb-native-feature-importance-v1'
FIELDS = ('dataset', 'lead_count', 'diagnosis', 'feature', 'signal_lead', 'statistic',
          'split_count', 'gain', 'total_gain', 'gain_fraction', 'total_gain_fraction',
          'rank_total_gain', 'model_kind')


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def note(message):
    print(f'[{stamp()}] {message}', flush=True)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def csv_bytes(rows, fields):
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode('utf-8')


def json_bytes(data):
    return (json.dumps(data, indent=2, allow_nan=False, sort_keys=True) + '\n').encode('utf-8')


def decode_feature(name, names):
    if name in names:
        return names.index(name)
    m = re.fullmatch(r'f(\d+)', str(name))
    if m and int(m.group(1)) < len(names):
        return int(m.group(1))
    raise ValueError(f'Unknown XGBoost feature name/index: {name}')


def importance_for_model(payload, feature_names):
    booster = xgb.Booster(params={'nthread': 1})
    # XGBoost's JSON model file is the repo's documented native serialization.
    booster.load_model(bytearray(payload))
    sources = {}
    for kind in ('weight', 'gain', 'total_gain'):
        scored = booster.get_score(importance_type=kind)
        converted = defaultdict(float)
        for label, value in scored.items():
            idx = decode_feature(label, feature_names)
            converted[idx] += float(value)
        sources[kind] = converted
    # Gain is average improvement conditional on use; total_gain is cumulative.
    # Rank by total_gain because it accounts for both improvement and frequency.
    weights = [sources['weight'].get(i, 0.0) for i in range(len(feature_names))]
    gains = [sources['gain'].get(i, 0.0) for i in range(len(feature_names))]
    totals = [sources['total_gain'].get(i, 0.0) for i in range(len(feature_names))]
    if any(v < 0 for v in totals + gains + weights):
        raise ValueError('Unexpected negative XGBoost importance')
    # XGBoost uses 0 for unselected features; no split means all zero.
    return weights, gains, totals


def run():
    client = storage.Client()
    bucket = client.bucket(BUCKET)
    local_script = Path(__file__).read_bytes()
    code_hash = sha(local_script)
    note(f'START: xgboost {xgb.__version__}; script sha256 {code_hash[:12]}')
    # Inventory only final model bundles, not enormous feature caches or raw ECG data.
    bundles = {}
    for obj in client.list_blobs(BUCKET, prefix=INPUT + '/'):
        m = re.fullmatch(re.escape(INPUT) + r'/([^/]+)/fit/models/model_(12|6|4|3|2)/bundle\.json', obj.name)
        if m:
            key = (m.group(1), int(m.group(2)))
            if key in bundles:
                raise ValueError(f'Duplicate GCS model bundle: {key}')
            bundles[key] = obj.name
    expected = {(d, l) for d in DATASETS for l in LEADS}
    if set(bundles) != expected:
        raise RuntimeError(f'XGBoost model bundle inventory mismatch: missing={sorted(expected-set(bundles))} extra={sorted(set(bundles)-expected)}')
    note('PASS: all 20 final XGBoost model bundles present.')

    all_rows = []
    summaries = []
    for index, (dataset, lead) in enumerate(((d, l) for d in DATASETS for l in LEADS), 1):
        base = f'{INPUT}/{dataset}/fit/models/model_{lead}'
        out = f'{OUTPUT}/{dataset}/lead{lead}'
        raw_bundle = bucket.blob(bundles[(dataset, lead)]).download_as_bytes()
        bundle_hash = sha(raw_bundle)
        info = json.loads(raw_bundle)
        if info.get('version') != 1 or info.get('feature_names') != FEATURE_NAMES or info.get('feature_version') != 'waveform-summary-v1.1':
            raise ValueError(f'Feature schema mismatch: {dataset} lead{lead}')
        labels, entries = info.get('label_names'), info.get('models')
        if not isinstance(labels, list) or len(labels) != 4 or len(set(labels)) != 4 or len(entries or []) != len(labels):
            raise ValueError(f'Diagnosis/model metadata invalid: {dataset} lead{lead}')

        hash_inputs = {'bundle.json': bundle_hash}
        data_by_label = []
        for j, (label, entry) in enumerate(zip(labels, entries)):
            if 'constant' in entry:
                if set(entry) != {'constant'} or entry['constant'] not in (0, 0.0, 1, 1.0):
                    raise ValueError(f'Invalid constant model: {dataset} {lead} {label}')
                weights = gains = totals = [0.0] * len(FEATURE_NAMES)
                kind = 'constant'
            else:
                fname = f'label_{j}.json'
                if set(entry) != {'file', 'sha256'} or entry['file'] != fname:
                    raise ValueError(f'Unexpected native model entry: {dataset} {lead} {label}')
                raw_model = bucket.blob(f'{base}/{fname}').download_as_bytes()
                if sha(raw_model) != entry['sha256']:
                    raise ValueError(f'XGBoost model hash mismatch: {dataset} {lead} {label}')
                hash_inputs[fname] = entry['sha256']
                weights, gains, totals = importance_for_model(raw_model, FEATURE_NAMES)
                kind = 'xgboost'
            tot = sum(totals)
            order = sorted(range(len(FEATURE_NAMES)), key=lambda k: (-totals[k], FEATURE_NAMES[k]))
            ranks = {k: p + 1 for p, k in enumerate(order)}
            data_by_label.append(dict(diagnosis=label, model_kind=kind, split_count=int(sum(weights)),
                                      n_features_used=sum(v > 0 for v in weights), total_gain=float(tot)))
            for k, name in enumerate(FEATURE_NAMES):
                xlead, stat = name.split('/')
                all_rows.append(dict(dataset=dataset, lead_count=lead, diagnosis=label, feature=name,
                                     signal_lead=xlead, statistic=stat, split_count=int(weights[k]),
                                     gain=float(gains[k]), total_gain=float(totals[k]),
                                     gain_fraction=float(gains[k] / sum(gains)) if sum(gains) > 0 else 0.0,
                                     total_gain_fraction=float(totals[k] / tot) if tot > 0 else 0.0,
                                     rank_total_gain=ranks[k], model_kind=kind))
        per_rows = [row for row in all_rows if row['dataset'] == dataset and row['lead_count'] == lead]
        csv_data = csv_bytes(per_rows, FIELDS)
        report = dict(version=VERSION, dataset=dataset, lead_count=lead, diagnoses=data_by_label,
                      input_sha256=hash_inputs, feature_version=info['feature_version'],
                      source_xgboost_version=info.get('xgboost_version'),
                      reader_xgboost_version=xgb.__version__, source_bundle_gcs=f'gs://{BUCKET}/{base}/bundle.json',
                      interpreter_script_sha256=code_hash,
                      interpretation='Native XGBoost split gain/total_gain/weight; diagnostic model-specific, not causal or permutation importance.')
        report_data = json_bytes(report)
        expected_meta = dict(version=VERSION, dataset=dataset, lead_count=lead,
                             interpreter_script_sha256=code_hash, input_sha256=hash_inputs,
                             output_sha256={'importance.csv': sha(csv_data), 'provenance.json': sha(report_data)})
        marker_name = f'{out}/COMPLETE.json'
        existing = bucket.get_blob(marker_name)
        if existing is not None:
            prev = json.loads(existing.download_as_text())
            if prev != expected_meta:
                raise RuntimeError(f'Existing completion provenance differs for {dataset} lead{lead}. Refusing overwrite.')
            for name, digest in expected_meta['output_sha256'].items():
                saved = bucket.blob(f'{out}/{name}').download_as_bytes()
                if sha(saved) != digest:
                    raise RuntimeError(f'Previously committed output hash mismatch: {out}/{name}')
            note(f'{index}/20 SKIP VERIFIED COMPLETE: {dataset} lead{lead}')
        else:
            # Prevent silently replacing partial output with mismatched content.
            for name, raw in [('importance.csv', csv_data), ('provenance.json', report_data)]:
                obj = bucket.blob(f'{out}/{name}')
                if obj.exists():
                    if sha(obj.download_as_bytes()) != sha(raw):
                        raise RuntimeError(f'Existing incomplete output differs: {obj.name}')
                else:
                    obj.upload_from_string(raw, content_type='text/csv' if name.endswith('.csv') else 'application/json', if_generation_match=0)
            bucket.blob(marker_name).upload_from_string(json_bytes(expected_meta), content_type='application/json', if_generation_match=0)
            note(f'{index}/20 COMMITTED: {dataset} lead{lead}')
        summaries.extend(data_by_label)

    # Aggregate results from all 20 completed models: stable feature schema.
    if len(all_rows) != 20 * 4 * 120:
        raise RuntimeError('Incomplete feature importance matrix')
    combined = csv_bytes(all_rows, FIELDS)
    # Macro mean is across diagnoses within each fitted lead-specific model.
    macro = defaultdict(list)
    # Stability summary: same feature across datasets, lead configurations, diagnoses.
    by_feature_label = defaultdict(list)
    for r in all_rows:
        macro[(r['dataset'], r['lead_count'], r['feature'])].append(r['total_gain_fraction'])
        by_feature_label[(r['diagnosis'], r['feature'])].append(r['total_gain_fraction'])
    macro_rows = [dict(dataset=d, lead_count=l, feature=f, mean_normalized_total_gain=sum(vals)/len(vals))
                  for (d, l, f), vals in sorted(macro.items())]
    stability_rows = [dict(diagnosis=diag, feature=f, mean_normalized_total_gain=sum(vals)/len(vals),
                           n_models=len(vals), nonzero_models=sum(x > 0 for x in vals))
                      for (diag, f), vals in sorted(by_feature_label.items())]
    aggregate_files = {'all_importance.csv': combined,
                       'macro_feature_importance.csv': csv_bytes(macro_rows, ('dataset','lead_count','feature','mean_normalized_total_gain')),
                       'across_models_stability.csv': csv_bytes(stability_rows, ('diagnosis','feature','mean_normalized_total_gain','n_models','nonzero_models'))}
    aggroot = f'{OUTPUT}/summary'
    for name, data in aggregate_files.items():
        obj = bucket.blob(f'{aggroot}/{name}')
        if obj.exists():
            if sha(obj.download_as_bytes()) != sha(data):
                raise RuntimeError(f'Existing aggregate output differs: {name}')
        else:
            obj.upload_from_string(data, content_type='text/csv', if_generation_match=0)
    summary_complete = dict(version=VERSION, interpreter_script_sha256=code_hash,
                            output_sha256={name: sha(data) for name, data in aggregate_files.items()},
                            n_model_bundles=20, n_diagnosis_models=80, n_feature_rows=len(all_rows))
    obj = bucket.blob(f'{aggroot}/COMPLETE.json')
    if obj.exists():
        if json.loads(obj.download_as_text()) != summary_complete:
            raise RuntimeError('Aggregate completion provenance differs')
    else:
        obj.upload_from_string(json_bytes(summary_complete), content_type='application/json', if_generation_match=0)
    note('DONE: 20/20 XGBoost bundles; 80 diagnosis models; summary committed.')


if __name__ == '__main__':
    try:
        run()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
