"""Person B: held-out-dataset rotations and the read-only split API.

Consumers (C, D, E, F) only use the *read* API at the bottom of this file:

    from src.data.splits import load_split, label_columns, mask_columns
    from src.data.loader import ECGDataset
    rows = load_split('Ningbo', 'train').to_dict('records')   # never pass the DataFrame
    ds = ECGDataset(rows, data_root=DATA_ROOT, label_columns=label_columns())

Inputs
    ``manifests/labels/record_labels.csv.gz`` and ``label_map.json`` (from
    ``scripts/build_labels.py``) plus the ``split`` block of ``configs/labels.json``.
Outputs (written by ``scripts/build_splits.py``)
    ``manifests/splits/rotation_heldout_<D>.csv.gz`` (all included records, split
    in {train, val, test}), ``smoke_heldout_<D>.csv.gz`` (~1,000 records) and
    ``split_meta.json``. ``<D>`` is A's dataset string.

Design
    - Only included records (``training_eligible == 1``) are split.
    - Group key: connected components over a shared non-empty ``patient_id`` and a
      shared ``physical_sha256``. Groups never straddle train/val.
    - Train/val is assigned ONCE per dataset (StratifiedGroupKFold, one fold = val,
      stratified on the K-label combination with strata < ``rare_stratum_min``
      collapsed into ``rare``) and reused by every rotation where that dataset is
      in the development pool. The held-out dataset is entirely ``test``.

Test command: ``python -m pytest tests/test_splits.py``
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .labels import DATASETS, LABELS_DIR, REPO, read_table

SPLITS_DIR = REPO / 'manifests/splits'
SPLITS = ('train', 'val', 'test')
ROTATION_COLUMNS = ['dataset', 'record_id', 'record_key', 'relative_header', 'signal_eligible',
                    'training_eligible', 'physical_sha256', 'raw_diagnosis', 'patient_id',
                    'patient_identity_status', 'group_id', 'split']


def rotation_filename(held_out: str, smoke: bool = False) -> str:
    _check_dataset(held_out)
    return f'{"smoke" if smoke else "rotation"}_heldout_{held_out}.csv.gz'


def _check_dataset(held_out: str) -> None:
    if held_out not in DATASETS:
        raise ValueError(f'held_out_dataset must be one of {DATASETS}, got {held_out!r}')


# ------------------------------------------------------------------ build side
def group_ids(frame: pd.DataFrame) -> pd.Series:
    """Connected components over shared patient_id / physical_sha256 within a dataset.

    The group id is ``<dataset>/<smallest record_id in the component>`` so it is
    stable and readable. Empty patient_id or hash never links records.
    """
    keys = list(zip(frame['dataset'], frame['record_id']))
    parent = {key: key for key in keys}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(a, b):
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[max(root_a, root_b)] = min(root_a, root_b)

    for column in ('patient_id', 'physical_sha256'):
        first_seen = {}
        for key, value in zip(keys, frame[column]):
            if not value:
                continue
            link = (key[0], value)  # scoped by dataset
            if link in first_seen:
                union(first_seen[link], key)
            else:
                first_seen[link] = key
    return pd.Series([f'{find(k)[0]}/{find(k)[1]}' for k in keys], index=frame.index, name='group_id')


def strat_keys(frame: pd.DataFrame, label_cols: list[str], rare_min: int) -> pd.Series:
    """K-label combination string per record, collapsing rare combos per dataset."""
    combo = frame[label_cols].astype(str).agg(''.join, axis=1)
    out = combo.copy()
    for dataset in frame['dataset'].unique():
        mask = frame['dataset'] == dataset
        counts = combo[mask].value_counts()
        rare = counts[counts < rare_min].index
        out[mask & combo.isin(rare)] = 'rare'
    return out


def assign_train_val(frame: pd.DataFrame, label_cols: list[str], n_splits: int, val_fold: int,
                     seed: int, rare_min: int) -> pd.Series:
    """'train'/'val' for every included record, decided independently per dataset."""
    from sklearn.model_selection import StratifiedGroupKFold

    roles = pd.Series('train', index=frame.index, name='split', dtype=object)
    for dataset in DATASETS:
        sub = frame[frame['dataset'] == dataset].sort_values('record_id', kind='mergesort')
        if sub.empty:
            continue
        y = strat_keys(sub, label_cols, rare_min).to_numpy()
        groups = sub['group_id'].to_numpy()
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)  # small 'rare' strata < n_splits
            folds = list(splitter.split(np.zeros(len(sub)), y, groups))
        _, val_idx = folds[val_fold]
        roles.loc[sub.index[val_idx]] = 'val'
    return roles


def build_rotations(record_labels: pd.DataFrame, label_cols: list[str], split_cfg: dict) -> dict:
    """Return {held_out_dataset: rotation DataFrame} over the included set."""
    included = record_labels[record_labels['training_eligible'] == '1'].copy()
    included['group_id'] = group_ids(included)
    included['dev_role'] = assign_train_val(
        included, label_cols, split_cfg['n_splits'], split_cfg['val_fold'],
        split_cfg['seed'], split_cfg['rare_stratum_min'])
    rotations = {}
    for held_out in DATASETS:
        rotation = included.copy()
        rotation['split'] = np.where(rotation['dataset'] == held_out, 'test', rotation['dev_role'])
        rotations[held_out] = rotation[ROTATION_COLUMNS + label_cols].reset_index(drop=True)
    return rotations


def _allocate(sizes: pd.Series, total: int) -> pd.Series:
    """Largest-remainder proportional allocation of ``total`` over strata."""
    total = min(total, int(sizes.sum()))
    exact = sizes / sizes.sum() * total
    base = np.floor(exact).astype(int)
    remainder = (exact - base).sort_values(ascending=False, kind='mergesort')
    for key in remainder.index[: total - int(base.sum())]:
        base[key] += 1
    return base


def smoke_subset(rotation: pd.DataFrame, label_cols: list[str], sizes: dict, seed: int) -> pd.DataFrame:
    """Deterministic stratified subset of each split (train/val by dataset x labels)."""
    rng = np.random.default_rng(seed)
    combo = rotation[label_cols].astype(str).agg(''.join, axis=1)
    keep = []
    for split in SPLITS:
        sub = rotation[rotation['split'] == split]
        stratum = (sub['dataset'] + '|' + combo[sub.index]) if split != 'test' else combo[sub.index]
        quota = _allocate(stratum.value_counts().sort_index(), sizes[split])
        for key in sorted(quota.index):
            members = sub[stratum == key].sort_values('record_key', kind='mergesort')
            take = rng.permutation(len(members))[: quota[key]]
            keep.extend(members.index[np.sort(take)])
    return rotation.loc[sorted(keep)].reset_index(drop=True)


# ------------------------------------------------------------------- read API
def load_label_map(path=None) -> dict:
    """The frozen label map (``manifests/labels/label_map.json``)."""
    return json.loads(Path(path or LABELS_DIR / 'label_map.json').read_text())


def label_columns(label_map: dict | None = None) -> list[str]:
    """``y_*`` columns in frozen index order == column order of every ``[K]`` tensor."""
    label_map = label_map or load_label_map()
    labels = sorted(label_map['labels'], key=lambda label: label['index'])
    return [label['column'] for label in labels]


def mask_columns(label_map: dict | None = None) -> list[str]:
    """``m_*`` mask columns; empty for label map v1 (no structurally absent labels)."""
    return list((label_map or load_label_map()).get('mask_columns', []))


def load_rotation(held_out_dataset: str, smoke: bool = False, splits_dir=None) -> pd.DataFrame:
    """All rows of one rotation file (strings; empty patient_id stays '')."""
    path = Path(splits_dir or SPLITS_DIR) / rotation_filename(held_out_dataset, smoke)
    return read_table(path)


def load_split(held_out_dataset: str, split: str, smoke: bool = False, splits_dir=None) -> pd.DataFrame:
    """Rows of ``split`` ('train'|'val'|'test') for the rotation holding out a dataset.

    Pass ``.to_dict('records')`` to A's ``ECGDataset``. Never re-split, re-stratify,
    filter the held-out set or reorder label columns.
    """
    if split not in SPLITS:
        raise ValueError(f'split must be one of {SPLITS}, got {split!r}')
    rotation = load_rotation(held_out_dataset, smoke, splits_dir)
    return rotation[rotation['split'] == split].reset_index(drop=True)
