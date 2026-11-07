"""Recover original PTB-XL patient IDs with validated joins; other IDs stay unknown.

Adapted from the earlier patient recovery workflow. Public source downloads are
opt-in. No patient inference from demographics or record-name similarity.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import wfdb

from src.data.preparation_io import (read_csv, relative_path, sha256_file,
                                     unique_rows, write_csv, write_json)
from src.data.preprocessing import LEADS, canonical_record


SOURCE_URL = 'https://physionet.org/files/ptb-xl/1.0.1/'
METADATA_SHA256 = 'cd9bf4e6445c5e022605857c4d6f90c90ff0e62df847da52efaebe94de786156'


def cached_source(relative, target, download):
    relative_path(relative)
    target = Path(target)
    if target.exists():
        return
    if not download:
        raise FileNotFoundError(f'Public source cache missing {relative}; pass --download to fetch it')
    with urlopen(SOURCE_URL + relative, timeout=60) as response:
        data = response.read()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + '.download.tmp')
    with temporary.open('xb') as stream:
        stream.write(data)
    temporary.replace(target)


def validate_ptb_join(ptb_rows, source_rows):
    """Age/sex confirm the ECG mapping; patient identity comes from source IDs."""
    source = {}
    for row in source_rows:
        identifier = int(row['ecg_id'])
        if identifier in source:
            raise ValueError('Duplicate original PTB-XL ecg_id')
        source[identifier] = row
    local_ids = []
    validation = []
    for row in ptb_rows:
        if not row['record_id'].startswith('HR'):
            raise ValueError('Unexpected PTB-XL Challenge record naming')
        identifier = int(row['record_id'][2:])
        local_ids.append(identifier)
        if identifier not in source:
            raise ValueError('Challenge ECG absent from original PTB-XL metadata')
        original = source[identifier]
        filename = relative_path(original['filename_hr'])
        if int(filename.name.split('_')[0]) != identifier:
            raise ValueError('Original PTB-XL filename/ECG mapping mismatch')
        sex_ok = {'0': 'Male', '1': 'Female'}[original['sex']] == row['sex_raw']
        source_age = float(original['age']) if original['age'] else None
        local_age = float(row['age_raw']) if row['age_raw'] else np.nan
        age_ok = (source_age == local_age or
                  (source_age is not None and source_age >= 90 and local_age == 300) or
                  (source_age is None and not np.isfinite(local_age)))
        validation.append(dict(record_id=row['record_id'], original_ecg_id=identifier,
            sex_matches=int(sex_ok), age_compatible=int(age_ok),
            age_rule='source_unknown' if source_age is None else
                     'over_89_deidentified_to_300' if source_age >= 90 else 'exact_age',
            patient_id=original['patient_id'], source_strat_fold=original['strat_fold']))
    if len(local_ids) != len(set(local_ids)) or set(local_ids) != set(source):
        raise ValueError('Original and local PTB-XL ECG key coverage differs')
    if not all(row['sex_matches'] and row['age_compatible'] for row in validation):
        raise ValueError('PTB-XL demographic mapping failed; do not assign patient IDs')
    return source, validation


def recover_patient_metadata(data_root, work_dir, source_cache=None, download=False):
    work = Path(work_dir)
    cache = Path(source_cache) if source_cache else work / 'source_metadata'
    metadata = cache / 'ptbxl_database_1.0.1.csv'
    cached_source('ptbxl_database.csv', metadata, download)
    if sha256_file(metadata) != METADATA_SHA256:
        raise ValueError('PTB-XL v1.0.1 metadata checksum differs from the validated source')
    local = read_csv(work / 'ecg_metadata_all.csv')
    unique_rows(local, 'metadata')
    ptb = [row for row in local if row['dataset'] == 'PTB-XL']
    source, validation = validate_ptb_join(ptb, read_csv(metadata))
    ids = {1, 21837}
    ids.update(int(row['record_id'][2:]) for row in sorted(ptb,
        key=lambda row: hashlib.sha256(('566-ptb-waveform-check|' + row['record_id']).encode()).hexdigest())[:22])
    selected = [row for row in ptb if int(row['record_id'][2:]) in ids]
    if len(selected) != 24:
        raise ValueError('The source-pinned PTB-XL recovery protocol requires 24 reference checks')

    def fetch(row):
        original = source[int(row['record_id'][2:])]
        for suffix in ('.hea', '.dat'):
            relative = original['filename_hr'] + suffix
            cached_source(relative, cache / 'original_waveform_checks' / relative_path(relative), download)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, selected))
    waveforms = []
    for row in selected:
        original = source[int(row['record_id'][2:])]
        _, challenge = canonical_record(row['relative_header'], data_root)
        src = wfdb.rdrecord(str(cache / 'original_waveform_checks' / original['filename_hr']))
        names = [name.upper() for name in src.sig_name]
        order = [names.index(name.upper()) for name in LEADS]
        physical = src.p_signal[:, order]
        difference = float(np.max(np.abs(challenge - physical))) if challenge.shape == physical.shape else None
        verified = difference is not None and np.isfinite(difference) and difference <= 1e-9
        waveforms.append(dict(record_id=row['record_id'], original_filename=original['filename_hr'],
            max_absolute_difference_mV=difference, verified=int(verified),
            original_header_sha256=sha256_file(cache / 'original_waveform_checks' / (original['filename_hr'] + '.hea')),
            original_signal_sha256=sha256_file(cache / 'original_waveform_checks' / (original['filename_hr'] + '.dat'))))
    if not all(row['verified'] for row in waveforms):
        raise ValueError('PTB-XL waveform mapping failed; do not assign patient IDs')
    result = []
    for row in local:
        if row['dataset'] == 'PTB-XL':
            original = source[int(row['record_id'][2:])]
            patient = 'PTB-XL/patient_' + str(int(float(original['patient_id'])))
            status = 'recovered_original_metadata_demographics_all_waveforms_sampled'
            provenance = SOURCE_URL + 'ptbxl_database.csv'
        elif row['patient_id_raw']:
            patient = row['dataset'] + '/patient_' + row['patient_id_raw']
            status = 'challenge_header_patient_id'
            provenance = 'Challenge header'
        else:
            patient = ''
            status = 'unknown_no_reliable_patient_identifier'
            provenance = 'Challenge header lacks patient ID; no record-name identity inference'
        result.append(dict(dataset=row['dataset'], record_id=row['record_id'],
                           patient_group=patient, patient_identity_status=status, provenance=provenance))
    write_csv(work / 'patient_groups.csv', result)
    write_csv(work / 'ptb_patient_join_demographics.csv', validation)
    write_csv(work / 'ptb_patient_join_waveforms.csv', waveforms)
    write_json(work / 'patient_recovery_summary.json', dict(
        source_url=SOURCE_URL + 'ptbxl_database.csv', source_sha256=sha256_file(metadata),
        ptb_records_joined=len(ptb), ptb_unique_patients=len({r['patient_group'] for r in result if r['dataset'] == 'PTB-XL'}),
        demographic_checks_passed=len(validation), original_waveform_checks=len(waveforms),
        original_waveform_checks_passed=sum(r['verified'] for r in waveforms),
        unknown_patient_records=sum(not r['patient_group'] for r in result),
        limitation='All demographic checks and 24 original-waveform checks support the mapping; waveform comparison is sampled. Identity is unknown where other source headers lack patient IDs.'))
    print(f'Recovered {len(ptb)} PTB-XL records; checked {len(waveforms)} original waveforms', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--work-dir', required=True, type=Path)
    parser.add_argument('--source-cache', type=Path)
    parser.add_argument('--download', action='store_true', help='Fetch missing public PTB-XL metadata/reference files')
    args = parser.parse_args()
    recover_patient_metadata(args.data_root, args.work_dir, args.source_cache, args.download)


if __name__ == '__main__':
    main()
