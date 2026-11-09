"""Actual A/B API integration with generated WFDB fixtures, NOT clinical data.

Run in a combined A/B/C checkout with data dependencies. Explicitly skipped in
C-only checkout because it intentionally does not duplicate A/B implementation.
"""
import csv
import gzip
import importlib.util

import pytest
import torch

pytestmark = pytest.mark.skipif(importlib.util.find_spec('src.data.splits') is None,
                                reason='Requires integrated A/B data modules and manifests')


def test_actual_loader_split_api_to_cnn(tmp_path, monkeypatch, capsys):
    import numpy as np
    import wfdb
    from src.data import splits
    from src.data.preprocessing import LEADS
    from scripts.check_rescnn import load_training_batch, check_batch, main
    from src.models.residual_cnn import ResidualCNN

    columns = splits.label_columns()
    label_map = splits.load_label_map()
    # Frozen map from B, but generated signals and a fixture manifest.
    rows = []
    for i, length in enumerate((2500, 5000)):
        name = f'fixture{i}'
        order = list(reversed(range(12)))
        signal = np.random.default_rng(i).normal(0, 0.1, (length, 12))
        wfdb.wrsamp(record_name=name, fs=500, units=['mV'] * 12,
                    sig_name=[LEADS[j] for j in order], p_signal=signal[:, order],
                    fmt=['16'] * 12, write_dir=str(tmp_path))
        rows.append(dict(dataset='PTB-XL', record_id=name, record_key=f'PTB-XL/{name}',
                         relative_header=f'{name}.hea', split='train', signal_eligible='1',
                         training_eligible='1', **{c: str((i + j) % 2) for j, c in enumerate(columns)}))
    # Unavailable held-out record ensures this path never tries to load test data.
    rows.append(dict(rows[0], dataset='Ningbo', record_id='must_not_load',
                     record_key='Ningbo/must_not_load', relative_header='missing.hea', split='test'))
    split_path = tmp_path / 'smoke_heldout_Ningbo.csv.gz'
    with gzip.open(split_path, 'wt', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    monkeypatch.setattr(splits, 'SPLITS_DIR', tmp_path)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        batch, actual_map, actual_columns = load_training_batch(tmp_path, 'Ningbo', 2)
        assert actual_map == label_map and actual_columns == columns
        assert batch['record_key'] == ['PTB-XL/fixture0', 'PTB-XL/fixture1']
        assert batch['waveform'].shape == (2, 12, 5000)
        assert batch['time_mask'].sum(dim=1).tolist() == [2500, 5000]
        assert batch['labels'].tolist() == [[float(row[c]) for c in columns] for row in rows[:2]]
        assert batch['label_mask'].eq(1).all()
        assert not batch['waveform'][0, :, 2500:].any()
        result = check_batch(ResidualCNN(label_map['K']), batch)
        assert result['forward_backward_update'] == 'passed'
        assert result['record_keys'] == batch['record_key']
        # Exercise B's split selector for the single-example acceptance case too.
        one, _, _ = load_training_batch(tmp_path, 'Ningbo', 1)
        assert check_batch(ResidualCNN(label_map['K']), one)['output_shape'] == [1, label_map['K']]
        monkeypatch.setattr('sys.argv', ['check_rescnn', '--data-root', str(tmp_path),
                                       '--held-out', 'Ningbo', '--batch-size', '2'])
        main()
        import json
        report = json.loads(capsys.readouterr().out)
        assert report['split'] == 'train' and report['label_columns'] == columns
        assert report['valid_samples'] == [2500, 5000]
    finally:
        torch.set_num_threads(old_threads)
