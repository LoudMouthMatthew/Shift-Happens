"""Explicit extraction resume, crash boundaries and rejection without mutation."""
import copy
import json
from pathlib import Path
import selectors
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest

from src.baselines import extraction_progress as durable
from src.baselines import xgboost_baseline as baseline
from src.evaluation.results import LEAD_COUNTS
from test_xgboost_extraction_progress import extract, progress, source


def snapshot(directory):
    """Observe names, bytes and modification times without following symlinks."""
    result = {}
    for path in sorted(directory.rglob('*')):
        relative = path.relative_to(directory).as_posix()
        if path.is_symlink():
            result[relative] = ('symlink', path.readlink().as_posix())
        elif path.is_file():
            result[relative] = (path.read_bytes(), path.stat().st_mtime_ns)
        else:
            result[relative] = ('directory',)
    return result


def interrupted(source, output, fail_at=3):
    source['control']['fail_at'] = fail_at
    with pytest.raises(RuntimeError, match='read interruption'):
        extract(output)
    source['control']['fail_at'] = None
    source['calls'].clear()


def assert_same_caches(left, right):
    for split in ('train', 'val', 'test'):
        for lead in LEAD_COUNTS:
            name = f'{split}_{lead}.npz'
            with np.load(left/name, allow_pickle=False) as a, np.load(right/name, allow_pickle=False) as b:
                assert set(a.files) == set(b.files)
                for field in a.files:
                    np.testing.assert_array_equal(a[field], b[field])


@pytest.mark.parametrize('fail_at', [0, 1, 2, 3, 5, 6, 8, 10])
def test_resume_reads_only_uncommitted_records_and_matches_uninterrupted(source, tmp_path, fail_at):
    reference, output = tmp_path/'reference', tmp_path/'resumed'
    extract(reference)
    source['calls'].clear()
    interrupted(source, output, fail_at)
    old = progress(output)
    committed = {unit['path']: snapshot(output)[unit['path']] for unit in old['chunks']}
    count = sum(unit['stop']-unit['start'] for unit in old['chunks'])
    extract(output, resume=True)
    assert source['calls'] == source['rotation'].record_key.tolist()[count:]
    assert progress(output)['stage'] == 'complete'
    assert not (output/'INCOMPLETE').exists()
    for name, observation in committed.items():
        assert snapshot(output)[name] == observation
    assert_same_caches(output, reference)


def test_published_uncommitted_chunk_is_quarantined_and_recomputed(source, tmp_path):
    output = tmp_path/'cache'
    original = baseline.write_json_atomic

    def fail_commit(path, state):
        if path.name == 'progress.json' and state['chunks']:
            raise OSError('synthetic state commit interruption')
        original(path, state)

    with patch.object(baseline, 'write_json_atomic', fail_commit):
        with pytest.raises(OSError, match='state commit interruption'):
            extract(output)
    orphan = output/'chunks/train_00000000.npz'
    old_bytes = orphan.read_bytes()
    assert progress(output)['chunks'] == []
    source['calls'].clear()
    extract(output, resume=True)
    assert source['calls'] == source['rotation'].record_key.tolist()
    preserved = list((output/'.quarantine').glob('recovery-*/chunks/train_00000000.npz'))
    assert len(preserved) == 1 and preserved[0].read_bytes() == old_bytes
    assert progress(output)['stage'] == 'complete'


def test_failed_chunk_write_is_preserved_and_retried(source, tmp_path):
    output = tmp_path/'cache'

    def fail_write(stream, **kwargs):
        stream.write(b'partial chunk bytes')
        raise OSError('synthetic write interruption')

    with patch.object(baseline.np, 'savez_compressed', fail_write):
        with pytest.raises(OSError, match='write interruption'):
            extract(output)
    source['calls'].clear()
    extract(output, resume=True)
    assert source['calls'] == source['rotation'].record_key.tolist()
    assert not list((output/'.staging').iterdir())
    preserved = list((output/'.quarantine').rglob('train_00000000.npz'))
    assert any(path.read_bytes() == b'partial chunk bytes' for path in preserved)


def test_resume_assembly_reuses_committed_archive_without_loading_waveforms(source, tmp_path):
    output = tmp_path/'cache'
    original = baseline._save_features

    def fail_second_archive(path, *args):
        if path.name == 'train_6.npz':
            raise OSError('synthetic assembly interruption')
        original(path, *args)

    with patch.object(baseline, '_save_features', fail_second_archive):
        with pytest.raises(OSError, match='assembly interruption'):
            extract(output)
    saved = snapshot(output)['train_12.npz']
    assert set(progress(output)['artifacts']) == {'train_12.npz'}
    with patch('src.data.loader.ECGDataset', side_effect=AssertionError('must not reopen raw data')):
        extract(output, resume=True)
    assert snapshot(output)['train_12.npz'] == saved
    assert progress(output)['stage'] == 'complete'


def test_uncommitted_final_archive_is_quarantined_before_assembly_retry(source, tmp_path):
    output = tmp_path/'cache'
    original = baseline.write_json_atomic

    def fail_first_archive_commit(path, state):
        if path.name == 'progress.json' and len(state['artifacts']) == 1:
            raise OSError('synthetic final archive commit interruption')
        original(path, state)

    with patch.object(baseline, 'write_json_atomic', fail_first_archive_commit):
        with pytest.raises(OSError, match='final archive commit interruption'):
            extract(output)
    original_bytes = (output/'train_12.npz').read_bytes()
    assert progress(output)['artifacts'] == {}
    with patch('src.data.loader.ECGDataset', side_effect=AssertionError('must not reopen raw data')):
        extract(output, resume=True)
    preserved = list((output/'.quarantine').glob('recovery-*/train_12.npz'))
    assert len(preserved) == 1 and preserved[0].read_bytes() == original_bytes


def test_already_complete_resume_does_not_read_raw_data_or_rewrite_files(source, tmp_path):
    output = tmp_path/'cache'
    extract(output)
    before = snapshot(output)
    source['calls'].clear()
    with patch('src.data.loader.ECGDataset', side_effect=AssertionError('raw data reopened')), \
            patch.object(baseline, 'publish_file', side_effect=AssertionError('artifact rewritten')), \
            patch.object(baseline, 'write_json_atomic', side_effect=AssertionError('state rewritten')):
        assert extract(output, resume=True) == output
    assert source['calls'] == []
    assert snapshot(output) == before


def test_resume_finalizes_complete_state_after_marker_unlink_interruption(source, tmp_path):
    output = tmp_path/'cache'
    original = Path.unlink

    def fail_marker(path, *args, **kwargs):
        if path.name == 'INCOMPLETE':
            raise OSError('synthetic marker unlink interruption')
        original(path, *args, **kwargs)

    with patch.object(Path, 'unlink', fail_marker):
        with pytest.raises(OSError, match='marker unlink interruption'):
            extract(output)
    assert progress(output)['stage'] == 'complete'
    before = snapshot(output)
    with patch('src.data.loader.ECGDataset', side_effect=AssertionError('raw data reopened')):
        extract(output, resume=True)
    before.pop('INCOMPLETE')
    assert snapshot(output) == before


def test_resume_after_complete_state_commit_interruption_skips_all_saved_archives(source, tmp_path):
    output = tmp_path/'cache'
    original = baseline.write_json_atomic

    def fail_complete(path, state):
        if path.name == 'progress.json' and state['stage'] == 'complete':
            raise OSError('synthetic completion commit interruption')
        original(path, state)

    with patch.object(baseline, 'write_json_atomic', fail_complete):
        with pytest.raises(OSError, match='completion commit interruption'):
            extract(output)
    assert progress(output)['stage'] == 'assembling'
    assert len(progress(output)['artifacts']) == 16
    before = {name: data for name, data in snapshot(output).items() if name.endswith('.npz')}
    with patch('src.data.loader.ECGDataset', side_effect=AssertionError('raw data reopened')), \
            patch.object(baseline, '_save_features', side_effect=AssertionError('cache rewritten')):
        extract(output, resume=True)
    assert all(snapshot(output)[name] == value for name, value in before.items())
    assert not (output/'INCOMPLETE').exists()


def test_resume_restores_missing_marker_before_attempting_further_work(source, tmp_path):
    output = tmp_path/'cache'
    interrupted(source, output)
    (output/'INCOMPLETE').unlink()

    def observe_marker(*args):
        assert (output/'INCOMPLETE').is_file()
        raise RuntimeError('controlled continuation failure')

    with patch.object(baseline, '_continue_extraction', observe_marker):
        with pytest.raises(RuntimeError, match='controlled continuation failure'):
            extract(output, resume=True)
    assert (output/'INCOMPLETE').exists()
    extract(output, resume=True)
    assert progress(output)['stage'] == 'complete'


@pytest.mark.parametrize('field', ['effective_data_config', 'label_names', 'mask_columns',
                                  'ordered_records_sha256', 'dependency_versions',
                                  'extraction_code_sha256', 'persistence_code_sha256'])
def test_changed_runtime_provenance_is_rejected_without_mutation(source, tmp_path, field):
    output = tmp_path/'cache'
    interrupted(source, output)
    # This orphan must not move if the provenance check fails.
    (output/'chunks/train_00000002.npz').write_bytes(b'uncommitted bytes')
    before = snapshot(output)
    original = baseline._extraction_provenance

    def changed(*args):
        value = original(*args)
        value[field] = 'changed runtime provenance'
        return value

    with patch.object(baseline, '_extraction_provenance', changed):
        with pytest.raises(ValueError, match='provenance mismatch'):
            extract(output, resume=True)
    assert snapshot(output) == before
    assert source['calls'] == []


@pytest.mark.parametrize('field', ['feature_version', 'manifest_sha256', 'label_map_sha256',
                                  'data_config_sha256', 'preprocessing_sha256', 'loader_sha256',
                                  'lead_masks_sha256', 'feature_code_sha256'])
def test_changed_cache_provenance_is_rejected_without_mutation(source, tmp_path, field):
    output = tmp_path/'cache'
    interrupted(source, output)
    before = snapshot(output)
    metadata = baseline.cache_metadata('Ningbo', True)
    metadata[field] = 'changed input fingerprint'
    with patch.object(baseline, 'cache_metadata', return_value=metadata):
        with pytest.raises(ValueError, match='provenance mismatch'):
            extract(output, resume=True)
    assert snapshot(output) == before


def test_different_chunk_size_is_rejected_without_mutation(source, tmp_path):
    output = tmp_path/'cache'
    interrupted(source, output)
    before = snapshot(output)
    with pytest.raises(ValueError, match='provenance mismatch'):
        extract(output, chunk_size=3, resume=True)
    assert snapshot(output) == before


@pytest.mark.parametrize('change', ['order', 'labels', 'physical_hash'])
def test_actual_rotation_changes_are_rejected_before_reads_or_writes(source, tmp_path, change):
    output = tmp_path/'cache'
    interrupted(source, output)
    before = snapshot(output)
    rotation = source['rotation'].copy()
    if change == 'order':
        rotation = rotation.iloc[::-1]
    elif change == 'labels':
        name = baseline.label_columns()[0]
        rotation.loc[rotation.index[-1], name] = str(1-int(rotation.iloc[-1][name]))
    else:
        rotation.loc[rotation.index[-1], 'physical_sha256'] = 'f'*64
    with patch.object(baseline, '_rotation', return_value=rotation):
        with pytest.raises(ValueError, match='provenance mismatch'):
            extract(output, resume=True)
    assert snapshot(output) == before
    assert source['calls'] == []


@pytest.mark.parametrize('mode', ['missing', 'corrupt'])
def test_bad_committed_chunk_is_not_silently_recomputed(source, tmp_path, mode):
    output = tmp_path/'cache'
    interrupted(source, output)
    chunk = output/progress(output)['chunks'][0]['path']
    if mode == 'missing':
        chunk.unlink()
    else:
        chunk.write_bytes(b'corrupt committed bytes')
    before = snapshot(output)
    with pytest.raises(ValueError, match='chunk is missing|chunk hash mismatch'):
        extract(output, resume=True)
    assert snapshot(output) == before
    assert source['calls'] == []


@pytest.mark.parametrize('mode', ['missing', 'corrupt'])
def test_bad_committed_final_archive_is_not_silently_regenerated(source, tmp_path, mode):
    output = tmp_path/'cache'
    extract(output)
    path = output/'train_12.npz'
    if mode == 'missing':
        path.unlink()
    else:
        path.write_bytes(b'corrupt final archive')
    before = snapshot(output)
    source['calls'].clear()
    with pytest.raises(ValueError, match='artifact missing or hash mismatch'):
        extract(output, resume=True)
    assert snapshot(output) == before
    assert source['calls'] == []


@pytest.mark.parametrize('mutation', ['version', 'duplicate', 'gap', 'traversal',
                                     'plan', 'complete', 'artifact', 'provenance'])
def test_invalid_state_coverage_is_rejected_without_mutation(source, tmp_path, mutation):
    output = tmp_path/'cache'
    interrupted(source, output, fail_at=5)
    state = progress(output)
    if mutation == 'version':
        state['version'] = True
    elif mutation == 'duplicate':
        state['chunks'].append(copy.deepcopy(state['chunks'][0]))
    elif mutation == 'gap':
        state['chunks'] = state['chunks'][1:]
    elif mutation == 'traversal':
        state['chunks'][0]['path'] = '../outside.npz'
    elif mutation == 'plan':
        state['plan'][0]['start'] = 1
    elif mutation == 'complete':
        state['stage'] = 'complete'
    elif mutation == 'artifact':
        state['artifacts']['../outside.npz'] = 'f'*64
    else:
        state['provenance'] = None
    durable.write_json_atomic(output/'progress.json', state)
    before = snapshot(output)
    with pytest.raises(ValueError):
        extract(output, resume=True)
    assert snapshot(output) == before
    assert source['calls'] == []


@pytest.mark.parametrize('location', ['root', 'chunks', 'staging', 'symlink'])
def test_unknown_files_and_symlinks_are_preserved_and_rejected(source, tmp_path, location):
    output = tmp_path/'cache'
    interrupted(source, output)
    if location == 'root':
        (output/'important-notes.txt').write_text('keep this')
    elif location == 'chunks':
        (output/'chunks/unknown.npz').write_bytes(b'keep this')
    elif location == 'staging':
        staging = output/'.staging/unit-abcdefgh'
        staging.mkdir(parents=True)
        (staging/'unknown.txt').write_text('keep this')
    else:
        outside = tmp_path/'outside.txt'
        outside.write_text('keep this')
        chunk = output/progress(output)['chunks'][0]['path']
        chunk.unlink()
        chunk.symlink_to(outside)
    before = snapshot(output)
    with pytest.raises(ValueError, match='Unknown|Unexpected'):
        extract(output, resume=True)
    assert snapshot(output) == before
    assert source['calls'] == []


@pytest.mark.parametrize('contents', ['{broken', '[]', '{}', '{"version":1,"version":2}', '{"x":NaN}'])
def test_malformed_state_is_rejected_without_mutation(source, tmp_path, contents):
    output = tmp_path/'cache'
    interrupted(source, output)
    (output/'progress.json').write_text(contents)
    before = snapshot(output)
    with pytest.raises(ValueError):
        extract(output, resume=True)
    assert snapshot(output) == before


def test_resume_requires_existing_recognized_state_and_boolean_flag(source, tmp_path):
    output = tmp_path/'absent'
    with pytest.raises(ValueError, match='existing extraction directory'):
        extract(output, resume=True)
    assert not output.exists()
    output.mkdir()
    (output/'keep.txt').write_text('legacy output')
    before = snapshot(output)
    with pytest.raises(ValueError, match='lock/state'):
        extract(output, resume=True)
    assert snapshot(output) == before
    with pytest.raises(ValueError, match='resume must be bool'):
        extract(tmp_path/'invalid', resume=1)
    assert not (tmp_path/'invalid').exists()


def test_second_writer_is_rejected_without_mutation(source, tmp_path):
    output = tmp_path/'cache'
    interrupted(source, output)
    before = snapshot(output)
    with durable.extraction_lock(output):
        with pytest.raises(ValueError, match='Another extraction writer'):
            extract(output, resume=True)
    assert snapshot(output) == before


def test_process_termination_releases_lock_without_deleting_lockfile(source, tmp_path):
    output = tmp_path/'cache'
    interrupted(source, output)
    code = '''
import sys
from pathlib import Path
from src.baselines.extraction_progress import extraction_lock
with extraction_lock(Path(sys.argv[1])):
    print('locked', flush=True)
    sys.stdin.read()
'''
    process = subprocess.Popen([sys.executable, '-c', code, str(output)],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            assert selector.select(timeout=10), 'lock child did not become ready'
        assert process.stdout.readline().strip() == 'locked'
        before = snapshot(output)
        with pytest.raises(ValueError, match='Another extraction writer'):
            extract(output, resume=True)
        assert snapshot(output) == before
    finally:
        process.terminate()
        process.communicate(timeout=10)
    assert (output/'.extraction.lock').is_file()
    extract(output, resume=True)
    assert progress(output)['stage'] == 'complete'


@pytest.mark.parametrize('target', ['progress.json', 'cache.json'])
def test_resume_quarantines_json_temp_after_atomic_replace_failure(source, tmp_path, target):
    output = tmp_path/'cache'
    original = durable.os.replace

    def fail_replace(src, dst):
        if Path(dst) == output/target:
            value = json.loads(Path(src).read_text())
            if target == 'cache.json' or value['chunks']:
                raise OSError('synthetic JSON replace interruption')
        original(src, dst)

    with patch.object(durable.os, 'replace', fail_replace):
        with pytest.raises(OSError, match='JSON replace interruption'):
            extract(output)
    temporary = list(output.glob(f'.{target}.*.tmp'))
    assert len(temporary) == 1
    saved_bytes = temporary[0].read_bytes()
    source['calls'].clear()
    extract(output, resume=True)
    assert not list(output.glob(f'.{target}.*.tmp'))
    preserved = list((output/'.quarantine').glob(f'recovery-*/.{target}.*.tmp'))
    assert len(preserved) == 1 and preserved[0].read_bytes() == saved_bytes
    assert progress(output)['stage'] == 'complete'


def test_quarantine_interruption_can_itself_be_resumed(source, tmp_path):
    output = tmp_path/'cache'
    interrupted(source, output)
    # Two recognized orphan artifacts, both uncommitted in the saved plan.
    (output/'chunks/train_00000002.npz').write_bytes(b'orphan A')
    (output/'chunks/train_00000004.npz').write_bytes(b'orphan B')
    original = durable.os.replace
    moved = []

    def interrupt_move(src, dst):
        if '.quarantine' in Path(dst).parts:
            if moved:
                raise OSError('synthetic quarantine interruption')
            moved.append(str(src))
        original(src, dst)

    with patch.object(durable.os, 'replace', interrupt_move):
        with pytest.raises(OSError, match='quarantine interruption'):
            extract(output, resume=True)
    assert len(moved) == 1
    assert source['calls'] == []
    extract(output, resume=True)
    evidence = {path.read_bytes() for path in (output/'.quarantine').rglob('*.npz')}
    assert evidence == {b'orphan A', b'orphan B'}
    assert progress(output)['stage'] == 'complete'


@pytest.mark.parametrize('field', ['record_key', 'y_true'])
def test_chunk_semantics_checked_even_when_committed_hash_matches(source, tmp_path, field):
    output = tmp_path/'cache'
    interrupted(source, output)
    state = progress(output)
    chunk = output/state['chunks'][0]['path']
    with np.load(chunk, allow_pickle=False) as saved:
        values = {key: saved[key] for key in saved.files}
    if field == 'record_key':
        values[field] = values[field][::-1]
    else:
        values[field][0, 0] = 1-values[field][0, 0]
    np.savez_compressed(chunk, **values)
    state['chunks'][0]['sha256'] = baseline.sha256_file(chunk)
    durable.write_json_atomic(output/'progress.json', state)
    before = snapshot(output)
    with pytest.raises(ValueError, match='differs from ordered manifest|labels/masks differ'):
        extract(output, resume=True)
    assert snapshot(output) == before
    assert source['calls'] == []


@pytest.mark.parametrize('holdout,smoke', [('Georgia', True), ('Ningbo', False)])
def test_changed_rotation_or_coverage_mode_rejected(source, tmp_path, holdout, smoke):
    output = tmp_path/'cache'
    interrupted(source, output)
    before = snapshot(output)
    with pytest.raises(ValueError, match='provenance mismatch'):
        baseline.extract_cache(held_out_dataset=holdout, smoke=smoke,
                               data_root='unused_synthetic_root', output_dir=output,
                               chunk_size=2, resume=True)
    assert snapshot(output) == before


def test_data_root_relocation_alone_does_not_invalidate_saved_work(source, tmp_path):
    output = tmp_path/'cache'
    interrupted(source, output)
    baseline.extract_cache(held_out_dataset='Ningbo', smoke=True,
                           data_root='different_synthetic_root', output_dir=output,
                           chunk_size=2, resume=True)
    assert progress(output)['stage'] == 'complete'


def test_missing_progress_is_not_adopted_as_a_legacy_cache(source, tmp_path):
    output = tmp_path/'cache'
    interrupted(source, output)
    (output/'progress.json').unlink()
    before = snapshot(output)
    with pytest.raises(ValueError, match='progress state'):
        extract(output, resume=True)
    assert snapshot(output) == before
    # Keeping only the new lock file must still prevent legacy fallback.
    empty = tmp_path/'not-legacy'
    empty.mkdir()
    (empty/'.extraction.lock').write_bytes(b'')
    with pytest.raises(ValueError, match='progress state is missing'):
        baseline._verify_complete_extraction(empty, baseline.cache_metadata('Ningbo', True))


def test_extract_cli_forwards_explicit_resume_and_chunk_size(tmp_path, monkeypatch):
    from scripts import run_xgboost
    output, raw = tmp_path/'output', tmp_path/'raw'
    monkeypatch.setattr(sys, 'argv', ['run_xgboost.py', 'extract', '--holdout', 'Ningbo',
                                    '--smoke', '--data-root', str(raw), '--output-dir', str(output),
                                    '--chunk-size', '2', '--resume'])
    with patch.object(baseline, 'extract_cache') as extract_call:
        run_xgboost.main()
    extract_call.assert_called_once_with(held_out_dataset='Ningbo', smoke=True,
                                         data_root=raw, output_dir=output,
                                         chunk_size=2, resume=True)
    assert not output.exists()
