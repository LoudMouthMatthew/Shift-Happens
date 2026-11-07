"""Raw-to-manifest preparation: signal faults, portable paths and strict joins."""
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat
import wfdb

from scripts.audit_data import inspect_record
from scripts.generate_data_manifest import generate_data_manifest
from scripts.index_data import index_data
from scripts.recover_patient_metadata import validate_ptb_join
from src.data.preparation_io import DATASETS, read_csv, write_csv
from src.data.preprocessing import LEADS


def make_matrix(root, name='sample', fault=None):
    root.mkdir(parents=True, exist_ok=True)
    digital = np.random.default_rng(566).integers(-800, 800, size=(2500, 12), dtype=np.int16)
    if fault == 'flat':
        digital[:, 2] = 0
    elif fault == 'missing':
        digital[100, 3] = -32768
    elif fault == 'saturation':
        digital[:100, 4] = 32767
    wfdb.wrsamp(record_name=name, fs=500, units=['mV'] * 12, sig_name=LEADS,
                d_signal=digital.astype(np.int64), fmt=['16'] * 12,
                adc_gain=[1000.] * 12, baseline=[0] * 12,
                comments=['Age: 40', 'Sex: Male', 'Dx: 111,222'], write_dir=str(root))
    header = wfdb.rdheader(str(root / name))
    header.file_name = [name + '.mat'] * 12
    header.byte_offset = [24] * 12
    header.wrheader(write_dir=str(root))
    matrix = digital.T.copy()
    if fault == 'checksum':
        matrix[1, 300] += 17  # Keep the original header checksum and initial value.
    savemat(root / (name + '.mat'), {'val': matrix}, format='4')
    return dict(dataset='Example', record_id=name, relative_header=name + '.hea')


@pytest.fixture
def audit_config():
    return json.loads((Path(__file__).resolve().parents[1] / 'configs/audit.json').read_text())


def test_header_index_has_only_relative_paths_and_keeps_raw_fields(tmp_path):
    raw, work = tmp_path / 'raw', tmp_path / 'work'
    for folder in DATASETS.values():
        make_matrix(raw / folder)
    rows = index_data(raw, work)
    assert len(rows) == 4
    assert [row['dataset'] for row in rows] == list(DATASETS)
    assert all(row['dx_raw'] == '111,222' and row['header_ok'] == 'True' for row in rows)
    assert all(not Path(row['relative_header']).is_absolute() for row in rows)
    assert str(tmp_path) not in (work / 'ecg_metadata_all.csv').read_text()


def test_clean_matrix_passes_audit(tmp_path, audit_config):
    row = make_matrix(tmp_path)
    result = inspect_record(row, tmp_path, audit_config)
    assert result['signal_eligible'] == 1
    assert result['checksum_mismatch_leads'] == ''
    assert len(result['physical_sha256']) == 64


def test_corruption_exclusion_is_general_not_a_record_blacklist(tmp_path, audit_config):
    row = make_matrix(tmp_path, 'unseen_id', 'checksum')
    result = inspect_record(row, tmp_path, audit_config)
    assert result['read_ok'] == 1
    assert result['signal_eligible'] == 0
    assert result['checksum_mismatch_leads'] == 'II'
    assert 'header_checksum_mismatch' in result['exclusion_reasons']


@pytest.mark.parametrize('fault,reason', [('flat', 'flat_lead'), ('missing', 'nonfinite_signal'),
                                        ('saturation', 'severe_adc_saturation')])
def test_signal_quality_exclusions(tmp_path, audit_config, fault, reason):
    row = make_matrix(tmp_path, fault=fault)
    result = inspect_record(row, tmp_path, audit_config)
    assert result['signal_eligible'] == 0
    assert result['checksum_mismatch_leads'] == ''
    assert reason in result['exclusion_reasons']


def test_patient_mapping_requires_compatible_demographics():
    local = [dict(record_id='HR00001', age_raw='300', sex_raw='Female'),
             dict(record_id='HR00002', age_raw='nan', sex_raw='Male')]
    source = [dict(ecg_id='1', filename_hr='records500/00000/00001_hr', age='91', sex='1', patient_id='5', strat_fold='1'),
              dict(ecg_id='2', filename_hr='records500/00000/00002_hr', age='', sex='0', patient_id='6', strat_fold='2')]
    _, checks = validate_ptb_join(local, source)
    assert all(row['age_compatible'] and row['sex_matches'] for row in checks)
    local[0]['sex_raw'] = 'Male'
    with pytest.raises(ValueError, match='demographic'):
        validate_ptb_join(local, source)


def test_export_is_deterministic_and_rejects_bad_joins(tmp_path):
    metadata = [dict(dataset='Example', record_id='R1', relative_header='example/R1.hea',
                    fs='500', n_samples='5000', duration_sec='10.0', leads='I|II', dx_raw='111,222')]
    quality = [dict(dataset='Example', record_id='R1', relative_header='example/R1.hea',
                   signal_eligible='0', exclusion_reasons='header_checksum_mismatch',
                   quality_flags='', physical_sha256='hash')]
    patients = [dict(dataset='Example', record_id='R1', patient_group='', patient_identity_status='unknown')]
    paths = [tmp_path / name for name in ('metadata.csv', 'quality.csv', 'patients.csv')]
    for path, rows in zip(paths, (metadata, quality, patients)):
        write_csv(path, rows)
    first, second = tmp_path / 'first.csv.gz', tmp_path / 'second.csv.gz'
    generate_data_manifest(*paths, first, tmp_path / 'first.json', '2026-11-07')
    generate_data_manifest(*paths, second, tmp_path / 'second.json', '2026-11-07')
    assert first.read_bytes() == second.read_bytes()
    assert read_csv(first)[0]['patient_id'] == ''
    assert read_csv(first)[0]['signal_eligible'] == '0'
    assert str(tmp_path) not in (tmp_path / 'first.json').read_text()
    with pytest.raises(FileExistsError):
        generate_data_manifest(*paths, first, tmp_path / 'first.json')
    write_csv(tmp_path / 'duplicate.csv', quality + quality)
    with pytest.raises(ValueError, match='duplicate'):
        generate_data_manifest(paths[0], tmp_path / 'duplicate.csv', paths[2],
                               tmp_path / 'bad.csv.gz', tmp_path / 'bad.json')
    write_csv(tmp_path / 'missing.csv', [dict(patients[0], record_id='R2')])
    with pytest.raises(ValueError, match='coverage'):
        generate_data_manifest(paths[0], paths[1], tmp_path / 'missing.csv',
                               tmp_path / 'bad.csv.gz', tmp_path / 'bad.json')
