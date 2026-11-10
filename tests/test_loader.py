"""Person A tests adapted from the existing data pipeline; no raw ECGs needed."""
import numpy as np
import pytest
import torch
import wfdb
from pathlib import Path
from torch.utils.data import DataLoader
from src.data.loader import ECGDataset, collate_ecg, read_manifest
from src.data.preprocessing import LEADS, canonical_record, physical_sha256, preprocess


def write_record(root, name='synthetic', length=2500):
    order = [7, 0, 11, 1, 10, 2, 9, 3, 8, 4, 6, 5]
    digital = (np.arange(length)[:, None] % 100 * np.arange(1, 13)[None, :] + 200).astype(np.int64)
    gains = np.arange(1, 13) * 100.
    baseline = np.arange(12) * 7 + 100
    wfdb.wrsamp(record_name=name, fs=500, sig_name=[LEADS[i] for i in order],
                units=['mV'] * 12, fmt=['16'] * 12, adc_gain=gains[order].tolist(),
                baseline=baseline[order].tolist(), d_signal=digital[:, order],
                comments=['Dx: 111,222'], write_dir=str(root))
    row = dict(dataset='synthetic', record_id=name, relative_header=name + '.hea',
               sample_rate_hz='500', n_samples=str(length), duration_seconds=str(length / 500),
               lead_names='|'.join(LEADS[i] for i in order), raw_diagnosis='111,222',
               patient_id='', patient_identity_status='unknown', signal_eligible='1')
    return row, (digital - baseline) / gains


def test_physical_scaling_and_named_leads(tmp_path):
    row, expected = write_record(tmp_path)
    rec, physical = canonical_record(row['relative_header'], tmp_path)
    assert rec.fs == 500
    np.testing.assert_allclose(physical, expected, rtol=0, atol=1e-12)


def test_padding_and_deterministic_read_with_metadata(tmp_path):
    row, _ = write_record(tmp_path)
    dataset = ECGDataset([row], tmp_path)
    first, second = dataset[0], dataset[0]
    assert torch.equal(first['waveform'], second['waveform'])
    assert first['metadata'] == second['metadata']
    assert first['waveform'].shape == (12, 5000)
    assert first['waveform'].dtype == torch.float32
    assert torch.isfinite(first['waveform']).all()
    assert first['time_mask'].sum() == 2500
    assert not first['waveform'][:, 2500:].any()
    assert first['metadata']['lead_names'] == LEADS
    assert first['metadata']['patient_id'] == ''
    assert first['metadata']['sample_rate_hz'] == 500
    np.testing.assert_allclose(np.median(first['waveform'][:, :2500].numpy(), axis=1), 0, atol=1e-6)


@pytest.mark.parametrize('batch_size', [1, 2])
def test_batches_keep_supplied_labels_and_metadata_aligned(tmp_path, batch_size):
    rows = [write_record(tmp_path, name, length)[0] for name, length in [('a', 2500), ('b', 5000)]]
    for i, row in enumerate(rows):
        row.update(target_a=str(i), target_b=str(1 - i))
    dataset = ECGDataset(rows, tmp_path, label_columns=['target_a', 'target_b'])
    batch = next(iter(DataLoader(dataset, batch_size=batch_size, collate_fn=collate_ecg)))
    assert batch['waveform'].shape == (batch_size, 12, 5000)
    assert batch['labels'].shape == (batch_size, 2)
    assert batch['record_key'] == ['synthetic/a', 'synthetic/b'][:batch_size]
    assert [m['record_id'] for m in batch['metadata']] == ['a', 'b'][:batch_size]
    assert batch['labels'][:, 0].tolist() == [0., 1.][:batch_size]


def test_preprocessing_rejects_invalid_inputs():
    signal = np.random.default_rng(566).normal(size=(5000, 12))
    bad = signal.copy(); bad[1, 3] = np.nan
    with pytest.raises(ValueError, match='Non-finite'):
        preprocess(bad, 500)
    bad = signal.copy(); bad[:, 3] = 0
    with pytest.raises(ValueError, match='Flat'):
        preprocess(bad, 500)
    with pytest.raises(ValueError, match='sampling'):
        preprocess(signal, 250)
    with pytest.raises(ValueError, match='length'):
        preprocess(np.ones((5001, 12)), 500)


def test_exclusions_and_manifest_mismatch_fail_explicitly(tmp_path):
    row, signal = write_record(tmp_path)
    with pytest.raises(ValueError, match='signal-eligible'):
        ECGDataset([dict(row, signal_eligible='0')], tmp_path)
    with pytest.raises(ValueError, match='sample_rate'):
        ECGDataset([dict(row, sample_rate_hz='250')], tmp_path)[0]
    with pytest.raises(ValueError, match='diagnosis'):
        ECGDataset([dict(row, raw_diagnosis='333')], tmp_path)[0]
    expected_hash = physical_sha256(signal, 500)
    assert ECGDataset([dict(row, physical_sha256=expected_hash)], tmp_path)[0]['record_key']
    with pytest.raises(ValueError, match='changed since audit'):
        ECGDataset([dict(row, physical_sha256='bad')], tmp_path)[0]
    # Production training may explicitly skip the expensive per-sample rehash after
    # the dataset snapshot has already been verified. Strict verification remains default.
    assert ECGDataset([dict(row, physical_sha256='bad')], tmp_path,
                      verify_waveform_hash=False)[0]['record_key']
    with pytest.raises(TypeError, match='verify_waveform_hash'):
        ECGDataset([row], tmp_path, verify_waveform_hash='no')
    with pytest.raises(ValueError, match='relative'):
        canonical_record('../outside.hea', tmp_path)


def test_known_checksum_failure_is_excluded_from_the_manifest(tmp_path):
    manifest = Path(__file__).resolve().parents[1] / 'manifests/data/dataset_manifest.csv.gz'
    matches = [row for row in read_manifest(manifest)
               if (row['dataset'], row['record_id']) == ('Ningbo', 'JS13118')]
    assert len(matches) == 1
    row = matches[0]
    assert row['signal_eligible'] == '0'
    assert row['validation_status'] == 'signal_excluded'
    assert 'header_checksum_mismatch' in row['exclusion_reasons'].split('|')
    # Rejection occurs before file access, even if the caller includes this row.
    with pytest.raises(ValueError, match='not signal-eligible: JS13118'):
        ECGDataset(matches, tmp_path)
