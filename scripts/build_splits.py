"""Person B step 3: record_labels.csv.gz -> 4 rotation manifests + smoke manifests.

Run from the repository root (after scripts.build_labels):
    python -m scripts.build_splits

Inputs: manifests/labels/record_labels.csv.gz, manifests/labels/label_map.json,
configs/labels.json (split block: n_splits, val_fold, seed, rare_stratum_min, smoke sizes).
Outputs: manifests/splits/rotation_heldout_<D>.csv.gz, smoke_heldout_<D>.csv.gz for
D in PTB-XL, Georgia, Chapman-Shaoxing, Ningbo, and split_meta.json.
Deterministic: same inputs + seed -> byte-identical files (gzip mtime fixed to 0).
Test command: python -m pytest tests/test_splits.py && python -m scripts.qa_splits
"""
from pathlib import Path

from src.data import labels as L
from src.data import splits as S

CODE_FILES = ['src/data/labels.py', 'src/data/splits.py', 'scripts/build_labels.py',
              'scripts/build_splits.py', 'configs/labels.json']


def build_splits(labels_dir=L.LABELS_DIR, splits_dir=S.SPLITS_DIR, config=L.LABEL_CONFIG):
    spec = L.load_spec(config)
    labels_dir, splits_dir = Path(labels_dir), Path(splits_dir)
    label_map = S.load_label_map(labels_dir / 'label_map.json')
    columns = S.label_columns(label_map)
    if columns != L.label_columns_from_spec(spec):
        raise ValueError('label_map.json and configs/labels.json disagree; rebuild labels first')
    record_labels = L.read_table(labels_dir / 'record_labels.csv.gz')
    split_cfg = spec['split']

    rotations = S.build_rotations(record_labels, columns, split_cfg)
    files, counts = {}, {}
    for held_out, rotation in rotations.items():
        name = S.rotation_filename(held_out)
        L.write_table(rotation, splits_dir / name)
        smoke = S.smoke_subset(rotation, columns, split_cfg['smoke_sizes'], split_cfg['seed'])
        smoke_name = S.rotation_filename(held_out, smoke=True)
        L.write_table(smoke, splits_dir / smoke_name)
        for file_name, frame in [(name, rotation), (smoke_name, smoke)]:
            files[file_name] = L.sha256_file(splits_dir / file_name)
            counts[file_name] = {split: {ds: int(((frame['split'] == split) & (frame['dataset'] == ds)).sum())
                                         for ds in L.DATASETS} for split in S.SPLITS}

    excluded = record_labels[record_labels['training_eligible'] != '1']
    meta = dict(
        label_map_version=label_map['version'],
        label_map_sha256=L.sha256_file(labels_dir / 'label_map.json'),
        record_labels_sha256=L.sha256_file(labels_dir / 'record_labels.csv.gz'),
        label_columns=columns, mask_columns=S.mask_columns(label_map),
        method=split_cfg['method'], n_splits=split_cfg['n_splits'], val_fold=split_cfg['val_fold'],
        nominal_val_fraction=round(1 / split_cfg['n_splits'], 4), seed=split_cfg['seed'],
        rare_stratum_min=split_cfg['rare_stratum_min'], smoke_sizes=split_cfg['smoke_sizes'],
        group_key='connected components over shared non-empty patient_id and shared physical_sha256, within dataset',
        upstream=spec['upstream'],
        code_sha256={path: L.sha256_file(L.REPO / path) for path in CODE_FILES},
        included=int((record_labels['training_eligible'] == '1').sum()),
        excluded_by_a=int((excluded['signal_eligible'] != '1').sum()),
        excluded_by_b=int((excluded['signal_eligible'] == '1').sum()),
        files=files, counts=counts)
    L.write_json(meta, splits_dir / 'split_meta.json')
    return meta


def main():
    meta = build_splits()
    for name, by_split in meta['counts'].items():
        print(name, {split: sum(v.values()) for split, v in by_split.items()})


if __name__ == '__main__':
    main()
