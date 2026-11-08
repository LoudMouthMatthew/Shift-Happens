"""Person B split tests on a synthetic 4-dataset frame with A's column names.

Run: python -m pytest tests/test_splits.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import labels as L
from src.data import splits as S

COLUMNS = ['y_NSR', 'y_SB', 'y_STach', 'y_TAb']
CFG = dict(n_splits=7, val_fold=0, seed=42, rare_stratum_min=20, smoke_sizes=dict(train=70, val=15, test=15))
REPO = Path(__file__).resolve().parents[1]


def synthetic_record_labels(n=280, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for ds in L.DATASETS:
        for i in range(n):
            rid = f'{ds[:2].upper()}{i:05d}'
            rhythm = rng.choice(3, p=[.5, .3, .2])
            y = ['1' if rhythm == 0 else '0', '1' if rhythm == 1 else '0', '1' if rhythm == 2 else '0',
                 '1' if rng.random() < .25 else '0']
            patient = f'{ds}/patient_{i // 3}' if ds == 'PTB-XL' else ''       # repeat patients in PTB-XL
            sha = f'{ds}-dup-{i // 2}' if i < 40 else f'{ds}-{i}'              # within-dataset duplicates
            rows.append(dict(dataset=ds, record_id=rid, record_key=f'{ds}/{rid}', relative_header=f'x/{rid}.hea',
                             patient_id=patient, patient_identity_status='x', raw_diagnosis='1',
                             signal_eligible='1', physical_sha256=sha, training_eligible='1',
                             exclusion_reasons='', **dict(zip(COLUMNS, y))))
    rows.append(dict(rows[0], record_id='EXCL', record_key='PTB-XL/EXCL', training_eligible='0',
                     physical_sha256='excl', patient_id=''))
    return pd.DataFrame(rows).astype(object)


@pytest.fixture(scope='module')
def rotations():
    return S.build_rotations(synthetic_record_labels(), COLUMNS, CFG)


def test_held_out_isolation_and_coverage(rotations):
    for held_out, r in rotations.items():
        assert ((r['dataset'] == held_out) == (r['split'] == 'test')).all()
        assert not r.duplicated(['dataset', 'record_id']).any()
        assert len(r) == 4 * 280 and 'PTB-XL/EXCL' not in set(r['record_key'])
        assert set(r['split']) == {'train', 'val', 'test'}


def test_train_val_role_is_the_same_in_every_rotation(rotations):
    roles = pd.concat([r.set_index('record_key')['split'].rename(d) for d, r in rotations.items()], axis=1)
    for key, row in roles.iterrows():
        dev_roles = {v for v in row if v != 'test'}
        assert len(dev_roles) == 1, key


def test_groups_never_straddle_train_and_val(rotations):
    for r in rotations.values():
        dev = r[r['split'] != 'test']
        for column in ('group_id', 'physical_sha256'):
            assert (dev.groupby(column)['split'].nunique() == 1).all()
        known = dev[dev['patient_id'] != '']
        assert (known.groupby('patient_id')['split'].nunique() == 1).all()


def test_val_fraction_and_stratification(rotations):
    r = rotations['Ningbo']
    for ds in ['PTB-XL', 'Georgia', 'Chapman-Shaoxing']:
        sub = r[r['dataset'] == ds]
        frac = (sub['split'] == 'val').mean()
        assert 0.09 < frac < 0.20, (ds, frac)


def test_group_ids_link_patient_and_hash_transitively():
    df = pd.DataFrame(dict(dataset=['A'] * 4, record_id=['r1', 'r2', 'r3', 'r4'],
                           patient_id=['p1', 'p1', '', ''], physical_sha256=['h1', 'h2', 'h2', 'h4'])).astype(object)
    g = S.group_ids(df).tolist()
    assert g[0] == g[1] == g[2] == 'A/r1' and g[3] == 'A/r4'
    # empty patient ids never link records
    df2 = pd.DataFrame(dict(dataset=['A', 'A'], record_id=['a', 'b'], patient_id=['', ''],
                            physical_sha256=['x', 'y'])).astype(object)
    assert len(set(S.group_ids(df2))) == 2


def test_determinism():
    first = S.build_rotations(synthetic_record_labels(), COLUMNS, CFG)
    second = S.build_rotations(synthetic_record_labels(), COLUMNS, CFG)
    for d in L.DATASETS:
        pd.testing.assert_frame_equal(first[d], second[d])


def test_smoke_subset_is_stratified_subset(rotations):
    r = rotations['Georgia']
    smoke = S.smoke_subset(r, COLUMNS, CFG['smoke_sizes'], 42)
    assert smoke['split'].value_counts().to_dict() == {'train': 70, 'val': 15, 'test': 15}
    full = r.set_index('record_key')
    assert (full.loc[smoke['record_key'], 'split'].to_numpy() == smoke['split'].to_numpy()).all()
    assert ((smoke['dataset'] == 'Georgia') == (smoke['split'] == 'test')).all()
    pd.testing.assert_frame_equal(smoke, S.smoke_subset(r, COLUMNS, CFG['smoke_sizes'], 42))


def test_read_api_round_trip(tmp_path, rotations):
    for d, r in rotations.items():
        L.write_table(r, tmp_path / S.rotation_filename(d))
    train = S.load_split('Ningbo', 'train', splits_dir=tmp_path)
    assert set(train['split']) == {'train'} and 'Ningbo' not in set(train['dataset'])
    assert (S.load_split('Ningbo', 'test', splits_dir=tmp_path)['dataset'] == 'Ningbo').all()
    georgia = S.load_split('Georgia', 'train', splits_dir=tmp_path)
    assert (georgia.loc[georgia['dataset'] == 'Chapman-Shaoxing', 'patient_id'] == '').all()  # '' not NaN
    with pytest.raises(ValueError):
        S.load_split('ningbo', 'train', splits_dir=tmp_path)   # A's exact strings only
    with pytest.raises(ValueError):
        S.load_split('Ningbo', 'dev', splits_dir=tmp_path)


def test_label_columns_follow_label_map_index_order():
    label_map = dict(labels=[dict(index=1, column='y_B'), dict(index=0, column='y_A')], mask_columns=[])
    assert S.label_columns(label_map) == ['y_A', 'y_B']
    assert S.mask_columns(label_map) == []


@pytest.mark.skipif(not (REPO / 'manifests/splits/split_meta.json').exists(), reason='splits not built')
def test_committed_rotations_hold_out_their_dataset():
    assert S.label_columns() == COLUMNS
    for d in L.DATASETS:
        r = S.load_rotation(d)
        assert ((r['dataset'] == d) == (r['split'] == 'test')).all()
        assert len(r) == 75653
        assert list(r.columns[-4:]) == COLUMNS
