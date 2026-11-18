"""Incremental extraction with synthetic waveforms and frozen label memberships."""
import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.baselines import extraction_progress as durable
from src.baselines import xgboost_baseline as baseline
from src.baselines.features import extract_features
from src.data.splits import load_rotation
from src.evaluation.results import LEAD_COUNTS, sha256_file


@pytest.fixture
def source(monkeypatch):
    torch = pytest.importorskip('torch')
    pytest.importorskip('wfdb')
    from src.masking.lead_masks import apply_lead_mask
    full = load_rotation('Ningbo', smoke=True)
    # Preserve non-contiguous dataframe indices to exercise positional chunking.
    rotation = pd.concat([full[full.split == split].iloc[:count]
                          for split, count in [('train', 5), ('val', 3), ('test', 3)]])
    monkeypatch.setattr(baseline, '_rotation', lambda experiment: rotation)
    calls = []
    control = dict(fail_at=None, wrong_id_at=None)
    positions = {key: i for i, key in enumerate(rotation.record_key)}

    def item(row):
        n = 80
        t = np.arange(n)/500
        gain = 1 + positions[row['record_key']]/10
        x = np.arange(1, 13)[:, None] * np.sin(2*np.pi*12*t)[None, :] * gain
        mask = np.arange(n) < 64
        x[:, ~mask] = 0
        return dict(waveform=torch.tensor(x, dtype=torch.float32),
                    time_mask=torch.tensor(mask), record_key=row['record_key'])

    class SyntheticDataset:
        def __init__(self, rows, **kwargs):
            assert kwargs['verify_waveform_hash'] is True
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            if control['fail_at'] == len(calls):
                raise RuntimeError('synthetic read interruption')
            row = self.rows[index]
            calls.append(row['record_key'])
            value = item(row)
            if control['wrong_id_at'] == len(calls)-1:
                value['record_key'] = 'wrong/identity'
            return value

    monkeypatch.setattr('src.data.loader.ECGDataset', SyntheticDataset)
    return dict(rotation=rotation, calls=calls, control=control, item=item,
                apply_mask=apply_lead_mask)


def extract(output, chunk_size=2, resume=False):
    return baseline.extract_cache(held_out_dataset='Ningbo', smoke=True,
                                  data_root='unused_synthetic_root', output_dir=output,
                                  chunk_size=chunk_size, resume=resume)


def progress(output):
    return json.loads((output/'progress.json').read_text())


def test_chunks_preserve_all_features_labels_identity_and_final_archives(source, tmp_path):
    output = tmp_path/'cache'
    extract(output)
    state = progress(output)
    assert state['stage'] == 'complete'
    assert len(state['chunks']) == 7  # ceil(5/2) + ceil(3/2) + ceil(3/2)
    assert len(state['artifacts']) == 16
    assert len(list(output.glob('*.npz'))) == 15
    assert not (output/'INCOMPLETE').exists()
    assert source['calls'] == source['rotation'].record_key.tolist()
    assert not list((output/'.staging').iterdir())
    assert str(tmp_path) not in (output/'progress.json').read_text()
    meta = baseline.cache_metadata('Ningbo', True)
    baseline._verify_complete_extraction(output, meta)
    for split in ('train', 'val', 'test'):
        rows = source['rotation'][source['rotation'].split == split]
        for lead in LEAD_COUNTS:
            actual, aligned = baseline.read_features(output/f'{split}_{lead}.npz',
                                                      source['rotation'], meta,
                                                      split=split, lead_count=lead)
            expected = []
            for row in rows.to_dict('records'):
                item = source['item'](row)
                expected.append(extract_features(source['apply_mask'](item['waveform'], lead),
                                                  item['time_mask']))
            np.testing.assert_array_equal(actual, np.stack(expected))
            np.testing.assert_array_equal(aligned['record_key'], rows.record_key.to_numpy())
    for unit in state['chunks']:
        assert sha256_file(output/unit['path']) == unit['sha256']


def test_read_interruption_keeps_only_committed_chunks_and_blocks_baseline(source, tmp_path):
    source['control']['fail_at'] = 3
    output = tmp_path/'cache'
    with pytest.raises(RuntimeError, match='read interruption'):
        extract(output)
    state = progress(output)
    assert state['stage'] == 'extracting'
    assert [(unit['start'], unit['stop']) for unit in state['chunks']] == [(0, 2)]
    unit = state['chunks'][0]
    rows = source['rotation'][source['rotation'].split == 'train'].iloc[:2]
    baseline._read_chunk(output/unit['path'], rows,
                         baseline._chunk_metadata(state['provenance'], unit), unit['sha256'])
    assert not list(output.glob('*.npz'))
    assert (output/'INCOMPLETE').exists()
    # Even removal of the marker must not make incomplete new-style state usable.
    (output/'INCOMPLETE').unlink()
    durable.write_json_atomic(output/'cache.json', baseline.cache_metadata('Ningbo', True))
    with patch.object(baseline, '_xgb_classifier') as classifier:
        with pytest.raises(ValueError, match='progress is incomplete'):
            baseline.run_baseline(held_out_dataset='Ningbo', smoke=True, seed=42,
                                  feature_dir=output, output_dir=tmp_path/'run',
                                  threshold_policy='per-lead')
        classifier.assert_not_called()
    assert not (tmp_path/'run').exists()


def test_partial_chunk_write_cannot_publish_or_commit(source, tmp_path, monkeypatch):
    def fail_write(stream, **values):
        stream.write(b'incomplete archive bytes')
        raise OSError('synthetic disk write failure')

    monkeypatch.setattr(baseline.np, 'savez_compressed', fail_write)
    output = tmp_path/'cache'
    with pytest.raises(OSError, match='disk write failure'):
        extract(output)
    assert progress(output)['chunks'] == []
    assert not list((output/'chunks').glob('*.npz'))
    assert list((output/'.staging').rglob('*.npz'))
    assert (output/'INCOMPLETE').exists()


def test_crash_after_chunk_publication_does_not_advance_committed_state(source, tmp_path, monkeypatch):
    original = baseline.write_json_atomic

    def fail_commit(path, state):
        if path.name == 'progress.json' and state['chunks']:
            raise OSError('synthetic progress commit failure')
        return original(path, state)

    monkeypatch.setattr(baseline, 'write_json_atomic', fail_commit)
    output = tmp_path/'cache'
    with pytest.raises(OSError, match='progress commit failure'):
        extract(output)
    assert len(list((output/'chunks').glob('*.npz'))) == 1
    assert progress(output)['chunks'] == []
    assert (output/'INCOMPLETE').exists()


def test_assembly_failure_retains_all_chunks_and_incomplete_state(source, tmp_path, monkeypatch):
    def fail_save(*args, **kwargs):
        raise OSError('synthetic final archive failure')

    monkeypatch.setattr(baseline, '_save_features', fail_save)
    output = tmp_path/'cache'
    with pytest.raises(OSError, match='final archive failure'):
        extract(output)
    state = progress(output)
    assert state['stage'] == 'assembling'
    assert len(state['chunks']) == 7
    assert state['artifacts'] == {}
    assert (output/'INCOMPLETE').exists()


def test_changed_committed_chunk_is_rejected_before_assembly(source, tmp_path, monkeypatch):
    original = baseline.write_json_atomic

    def corrupt_after_commit(path, state):
        original(path, state)
        if path.name == 'progress.json' and state.get('stage') == 'assembling':
            first = path.parent/state['chunks'][0]['path']
            first.write_bytes(b'corrupted committed chunk')

    monkeypatch.setattr(baseline, 'write_json_atomic', corrupt_after_commit)
    output = tmp_path/'cache'
    with pytest.raises(ValueError, match='chunk hash mismatch'):
        extract(output)
    assert not list(output.glob('*.npz'))
    assert (output/'INCOMPLETE').exists()


def test_chunk_size_changes_storage_only(source, tmp_path):
    extract(tmp_path/'small', chunk_size=2)
    extract(tmp_path/'large', chunk_size=256)
    for split in ('train', 'val', 'test'):
        for lead in LEAD_COUNTS:
            name = f'{split}_{lead}.npz'
            with np.load(tmp_path/'small'/name, allow_pickle=False) as a, \
                    np.load(tmp_path/'large'/name, allow_pickle=False) as b:
                assert set(a.files) == set(b.files)
                for field in a.files:
                    np.testing.assert_array_equal(a[field], b[field])


@pytest.mark.parametrize('field', ['record_key', 'y_true', 'features_2', 'metadata'])
def test_chunk_reader_rejects_bad_identity_truth_features_or_provenance(source, tmp_path, field):
    output = tmp_path/'cache'
    source['control']['fail_at'] = 2
    with pytest.raises(RuntimeError, match='read interruption'):
        extract(output)
    state = progress(output)
    unit = state['chunks'][0]
    path = output/unit['path']
    with np.load(path, allow_pickle=False) as saved:
        values = {key: saved[key] for key in saved.files}
    if field == 'record_key':
        values[field] = values[field][::-1]
    elif field == 'y_true':
        values[field][0, 0] = 1-values[field][0, 0]
    elif field == 'features_2':
        values[field][0, 0] = np.nan
    else:
        values[field] = np.asarray('{}')
    np.savez_compressed(path, **values)
    rows = source['rotation'][source['rotation'].split == 'train'].iloc[:2]
    # Even if supplied a matching content hash, semantic verification must fail.
    with pytest.raises(ValueError):
        baseline._read_chunk(path, rows, baseline._chunk_metadata(state['provenance'], unit),
                             sha256_file(path))


def test_final_hashes_detect_numerically_plausible_tampering(source, tmp_path):
    output = tmp_path/'cache'
    extract(output)
    path = output/'train_12.npz'
    with np.load(path, allow_pickle=False) as saved:
        values = {key: saved[key] for key in saved.files}
    values['features'][0, 0] += 1
    np.savez_compressed(path, **values)
    with patch.object(baseline, '_xgb_classifier') as classifier:
        with pytest.raises(ValueError, match='artifact missing or hash mismatch'):
            baseline.run_baseline(held_out_dataset='Ningbo', smoke=True, seed=42,
                                  feature_dir=output, output_dir=tmp_path/'run',
                                  threshold_policy='per-lead')
        classifier.assert_not_called()


@pytest.mark.parametrize('chunk_size', [0, -1, True, 1.5, '2'])
def test_invalid_chunk_size_rejected_without_creating_output(tmp_path, chunk_size):
    with pytest.raises(ValueError, match='positive integer'):
        extract(tmp_path/'cache', chunk_size=chunk_size)
    assert not (tmp_path/'cache').exists()


def test_wrong_loader_identity_does_not_commit_chunk(source, tmp_path):
    source['control']['wrong_id_at'] = 1
    with pytest.raises(ValueError, match='identity differs'):
        extract(tmp_path/'cache')
    assert progress(tmp_path/'cache')['chunks'] == []


def test_existing_directory_is_not_modified(source, tmp_path):
    output = tmp_path/'cache'
    output.mkdir()
    sentinel = output/'keep.txt'
    sentinel.write_text('existing work')
    with pytest.raises(FileExistsError):
        extract(output)
    assert sorted(path.name for path in output.iterdir()) == ['keep.txt']
    assert sentinel.read_text() == 'existing work'


def test_interrupted_json_replace_retains_previous_commit(tmp_path, monkeypatch):
    path = tmp_path/'progress.json'
    durable.write_json_atomic(path, dict(completed=1))

    def fail_replace(*args):
        raise OSError('synthetic rename failure')

    monkeypatch.setattr(durable.os, 'replace', fail_replace)
    with pytest.raises(OSError, match='rename failure'):
        durable.write_json_atomic(path, dict(completed=2))
    assert json.loads(path.read_text()) == dict(completed=1)
