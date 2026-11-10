"""Person B label tests: Dx parsing, equivalences, exclusions, NSR rule. No raw ECGs needed.

Run: python -m pytest tests/test_labels.py
"""
from pathlib import Path

import pandas as pd
import pytest

from src.data import labels as L

SPEC = L.load_spec()
REPO = Path(__file__).resolve().parents[1]


def a_row(dataset, record_id, dx, eligible='1', reasons='', sha=None, patient=''):
    """One row shaped like A's manifest (A's column names and string values)."""
    folder = {'PTB-XL': 'ptb-xl', 'Georgia': 'georgia', 'Chapman-Shaoxing': 'chapman_shaoxing',
              'Ningbo': 'ningbo'}[dataset]
    return dict(dataset=dataset, record_id=record_id, relative_header=f'{folder}/g1/{record_id}.hea',
                sample_rate_hz='500', n_samples='5000', duration_seconds='10.0',
                lead_names='I|II|III|aVR|aVL|aVF|V1|V2|V3|V4|V5|V6', raw_diagnosis=dx,
                patient_id=patient, patient_identity_status='unknown' if not patient else 'recovered',
                signal_eligible=eligible, validation_status='signal_eligible' if eligible == '1' else 'signal_excluded',
                exclusion_reasons=reasons, quality_flags='', physical_sha256=sha or f'sha-{dataset}-{record_id}')


def frame(rows):
    return pd.DataFrame(rows).astype(object)


def test_parse_dx_reads_only_the_dx_comment():
    header = 'HR00001 12 500 5000\nHR00001.mat 16+24 1000/mV 16 0 -115 13047 0 I\n# Age: 56\n#Dx: 251146004,426783006\n# Sex: F'
    assert L.parse_dx(header) == ['251146004', '426783006']
    assert L.parse_dx('rec 12 500 5000\n# Age: NaN') == []


def test_equivalent_codes_are_merged_and_match_official_mapping():
    eq = SPEC['equivalent_codes']
    assert L.code_set('713427006, 426783006', eq) == {'59118001', '426783006'}
    assert L.code_set('', eq) == frozenset()
    L.check_equivalences(SPEC, L.load_dx_mapping())  # raises if config != official Notes


def test_reference_files_match_pinned_hashes():
    for name, sha in SPEC['reference']['files'].items():
        assert L.sha256_file(L.REFERENCE_DIR / name) == sha


@pytest.mark.parametrize('dx,expected', [
    ('426783006', '1'),                       # plain sinus rhythm
    ('426783006,426177001', '0'),             # SR + SB (PTB-XL style) -> not NSR
    ('426783006,427084000', '0'),             # SR + STach
    ('426783006,164889003', '0'),             # SR + AF
    ('426783006,164890007', '0'),             # SR + AFL
    ('426783006,427393009', '1'),             # sinus arrhythmia is not a blocker
    ('426177001', '0'),
])
def test_harmonized_nsr_rule(dx, expected):
    nsr = SPEC['labels'][0]
    assert nsr['abbrev'] == 'NSR'
    assert L.label_values(L.code_set(dx, SPEC['equivalent_codes']), nsr, SPEC['equivalent_codes']) == expected


def synthetic_manifest():
    return frame([
        a_row('PTB-XL', 'HR00001', '426783006,426177001', patient='PTB-XL/patient_1'),
        a_row('Georgia', 'E00001', '164934002'),
        a_row('Chapman-Shaoxing', 'JS00001', '426177001', sha='same-ecg'),
        a_row('Ningbo', 'JS10650', '426177001,164934002', sha='same-ecg'),     # copy of JS00001
        a_row('Ningbo', 'JS13118', '164890007', eligible='0', reasons='header_checksum_mismatch'),
        a_row('Ningbo', 'JS20000', '427084000', eligible='0', reasons='flat_lead|nonfinite_signal'),
        a_row('Ningbo', 'S23074', '10370003'),
    ])


def test_build_record_labels_exclusions_and_labels():
    out, dups = L.build_record_labels(synthetic_manifest(), SPEC)
    out = out.set_index('record_key')
    assert len(out) == 7  # one row per A row, nothing dropped
    # B's only exclusion: the Ningbo copy, pointing at its Chapman twin
    assert out.loc['Ningbo/JS10650', 'training_eligible'] == '0'
    assert out.loc['Ningbo/JS10650', 'exclusion_reasons'] == 'duplicate_of_chapman_shaoxing:JS00001'
    assert out.loc['Chapman-Shaoxing/JS00001', 'training_eligible'] == '1'
    assert dups[['record_id', 'twin_record_id']].values.tolist() == [['JS10650', 'JS00001']]
    excluded = L.excluded_records(out.reset_index(), dups).set_index('record_id')
    assert excluded.loc['JS10650', 'twin_raw_diagnosis_diff'] == '1'
    assert excluded.loc['JS10650', 'twin_target_labels_diff'] == '1'
    # A exclusions carried verbatim, B adds nothing
    assert out.loc['Ningbo/JS13118', 'exclusion_reasons'] == 'header_checksum_mismatch'
    assert out.loc['Ningbo/JS13118', 'training_eligible'] == '0'
    assert out.loc['Ningbo/JS20000', 'exclusion_reasons'] == 'flat_lead|nonfinite_signal'
    # S23074 quirk: kept under its own id
    assert out.loc['Ningbo/S23074', 'training_eligible'] == '1'
    assert 'Ningbo/JS23074' not in out.index
    # labels: SR+SB in PTB-XL -> NSR 0, SB 1; no-target record stays all-zero
    assert out.loc['PTB-XL/HR00001', ['y_NSR', 'y_SB', 'y_STach', 'y_TAb']].tolist() == ['0', '1', '0', '0']
    assert out.loc['Ningbo/S23074', ['y_NSR', 'y_SB', 'y_STach', 'y_TAb']].tolist() == ['0', '0', '0', '0']
    assert list(out.reset_index().columns[-4:]) == ['y_NSR', 'y_SB', 'y_STach', 'y_TAb']


def test_unhandled_cross_dataset_duplicate_raises():
    rows = frame([a_row('PTB-XL', 'HR00001', '426783006', sha='x'), a_row('Georgia', 'E00001', '426783006', sha='x')])
    with pytest.raises(ValueError, match='Unhandled cross-dataset duplicate'):
        L.build_record_labels(rows, SPEC)


def test_a_excluded_duplicate_is_not_a_b_exclusion():
    rows = frame([a_row('Chapman-Shaoxing', 'JS00001', '426177001', sha='s'),
                  a_row('Ningbo', 'JS10650', '426177001', sha='s', eligible='0', reasons='flat_lead')])
    out, dups = L.build_record_labels(rows, SPEC)
    assert dups.empty
    assert out.set_index('record_id').loc['JS10650', 'exclusion_reasons'] == 'flat_lead'


def test_manifest_hash_check_rejects_changed_manifest(tmp_path):
    manifest = tmp_path / 'm.csv.gz'
    manifest.write_bytes(b'not the manifest')
    summary = tmp_path / 'summary.json'
    summary.write_text('{"manifest_gzip_sha256": "abc"}')
    with pytest.raises(ValueError, match='index_summary'):
        L.check_a_manifest(manifest, summary, None)


def test_write_table_gzip_is_byte_deterministic(tmp_path):
    df = frame([{'a': '1', 'b': ''}])
    L.write_table(df, tmp_path / 'x.csv.gz')
    first = (tmp_path / 'x.csv.gz').read_bytes()
    L.write_table(df, tmp_path / 'x.csv.gz')
    assert (tmp_path / 'x.csv.gz').read_bytes() == first
    assert L.read_table(tmp_path / 'x.csv.gz').loc[0, 'b'] == ''


@pytest.mark.skipif(not (REPO / 'manifests/labels/record_labels.csv.gz').exists(), reason='labels not built')
def test_committed_record_labels():
    rl = L.read_table(REPO / 'manifests/labels/record_labels.csv.gz').set_index('record_key')
    assert len(rl) == 77333 and (rl['training_eligible'] == '1').sum() == 75653
    assert rl.loc['Ningbo/JS13118', 'exclusion_reasons'] == 'header_checksum_mismatch'
    assert rl.loc['Ningbo/S23074', 'training_eligible'] == '1'
    b = rl[(rl['signal_eligible'] == '1') & (rl['training_eligible'] == '0')]
    assert len(b) == 71 and b['exclusion_reasons'].str.startswith('duplicate_of_chapman_shaoxing:').all()

    # Independently recompute duplicate semantics from the committed per-record table.
    full = rl.reset_index()
    duplicates = L.find_cross_dataset_duplicates(full)
    excluded = L.excluded_records(full, duplicates)
    b_excluded = excluded[excluded['excluded_by'] == 'B']
    assert len(b_excluded) == 71
    assert int((b_excluded['twin_raw_diagnosis_diff'] == '1').sum()) == 42
    assert int((b_excluded['twin_target_labels_diff'] == '1').sum()) == 0
