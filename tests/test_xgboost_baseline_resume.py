"""Restart-safe fitting/evaluation on synthetic cached features, never raw ECGs."""
import copy
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.baselines import baseline_progress as durable_run
from src.baselines import extraction_progress as durable
from src.baselines import xgboost_baseline as baseline
from src.data.splits import label_columns, load_rotation
from src.evaluation import results, plots
from src.evaluation.results import LEAD_COUNTS
from test_xgboost_baseline import StubClassifier
from test_xgboost_extraction_resume import snapshot


@pytest.fixture
def run_source(tmp_path, monkeypatch):
    full = load_rotation('Ningbo', smoke=True)
    rotation = pd.concat([full[full.split == split].iloc[:count]
                          for split, count in [('train', 8), ('val', 6), ('test', 6)]]).copy()
    # Both features and labels are synthetic; the fourth label exercises fallback.
    for j, name in enumerate(label_columns()):
        rotation[name] = ((np.arange(len(rotation))+j) % 2).astype(str) if j < 3 else '0'
    monkeypatch.setattr(baseline, '_rotation', lambda experiment: rotation)
    monkeypatch.setattr(results, '_rotation', lambda experiment: rotation)
    monkeypatch.setattr(baseline, '_xgb_classifier', lambda: StubClassifier)
    monkeypatch.setattr(StubClassifier, 'fit_calls', [])
    cache = tmp_path/'features'
    cache.mkdir()
    metadata = baseline.cache_metadata('Ningbo', True)
    rng = np.random.default_rng(45)
    for split in ('train', 'val', 'test'):
        rows = rotation[rotation.split == split]
        for lead in LEAD_COUNTS:
            x = rng.normal(size=(len(rows), 120)).astype(np.float32)
            x[:, 0] = {'train': -1, 'val': 0, 'test': 1}[split]
            x[:, 1] = lead
            baseline._save_features(cache/f'{split}_{lead}.npz', x, rows,
                                    dict(metadata, split=split, lead_count=lead))
    (cache/'cache.json').write_text(json.dumps(metadata))
    fit_history, predictions, evaluations = [], [], []
    original_fit, original_predict, original_evaluate = baseline.XGBoostBaseline.fit, baseline.XGBoostBaseline.predict_proba, baseline.evaluate_files

    def fit(self, x, y, label_mask=None):
        fit_history.append(int(x[0, 1]))
        assert (x[:, 0] == -1).all(), 'non-training features reached fitting'
        return original_fit(self, x, y, label_mask)

    def predict(self, x):
        predictions.append((int(x[0, 1]), int(x[0, 0])))
        return original_predict(self, x)

    def evaluate(*args, **kwargs):
        evaluations.append(str(args[1]))
        return original_evaluate(*args, **kwargs)

    monkeypatch.setattr(baseline.XGBoostBaseline, 'fit', fit)
    monkeypatch.setattr(baseline.XGBoostBaseline, 'predict_proba', predict)
    monkeypatch.setattr(baseline, 'evaluate_files', evaluate)
    return dict(cache=cache, rotation=rotation, fits=fit_history, predictions=predictions,
                evaluations=evaluations, stub=StubClassifier)


def run(source, output, *, resume=False, **changes):
    kwargs = dict(held_out_dataset='Ningbo', smoke=True, seed=42, feature_dir=source['cache'],
                  output_dir=output, threshold_policy='per-lead', resume=resume)
    kwargs.update(changes)
    return baseline.run_baseline(**kwargs)


def state(output):
    return json.loads((output/'progress.json').read_text())


def stop_after(source, output, count):
    original = baseline.write_json_atomic

    def interrupt(path, value):
        original(path, value)
        if path.name == 'progress.json' and len(value['units']) == count:
            raise RuntimeError('synthetic committed-unit interruption')

    with patch.object(baseline, 'write_json_atomic', interrupt):
        with pytest.raises(RuntimeError, match='committed-unit interruption'):
            run(source, output)


def compare_outputs(left, right, *, exact_metadata=True):
    for split in ('val', 'test'):
        for lead in LEAD_COUNTS:
            name = f'predictions/{split}_{lead}.npz'
            with np.load(left/name, allow_pickle=False) as a, np.load(right/name, allow_pickle=False) as b:
                for field in ('record_key', 'record_id', 'dataset_id', 'y_true', 'label_mask'):
                    np.testing.assert_array_equal(a[field], b[field])
                np.testing.assert_allclose(a['y_prob'], b['y_prob'], rtol=0, atol=baseline.RELOAD_ATOL)
                if exact_metadata:
                    np.testing.assert_array_equal(a['metadata'], b['metadata'])
    if exact_metadata:
        assert (left/'evaluation/results.csv').read_bytes() == (right/'evaluation/results.csv').read_bytes()
    a = json.loads((left/'evaluation/evaluation.json').read_text())
    b = json.loads((right/'evaluation/evaluation.json').read_text())
    assert a['thresholds'] == b['thresholds']
    assert a['threshold_policy'] == b['threshold_policy'] == 'per-lead'


@pytest.mark.parametrize('count', [0, 1, 3, 5, 6, 7, 11, 16, 17])
def test_resume_reuses_committed_units_and_matches_uninterrupted(run_source, tmp_path, count):
    reference, output = tmp_path/'reference', tmp_path/'resumed'
    run(run_source, reference)
    stop_after(run_source, output, count)
    saved = state(output)
    before = snapshot(output)
    committed = {path: before[path] for unit in saved['units'] for path in unit['files']}
    n_models = min(count, 5)
    n_predictions = max(0, min(count-6, 10))
    run_source['fits'].clear()
    run_source['predictions'].clear()
    run_source['evaluations'].clear()
    rows = run(run_source, output, resume=True)
    assert run_source['fits'] == list(LEAD_COUNTS)[n_models:]
    assert len([item for item in run_source['predictions'] if item[1] >= 0]) == 10-n_predictions
    assert len(run_source['evaluations']) == (0 if count == 17 else 1)
    assert all(snapshot(output)[path] == observation for path, observation in committed.items())
    assert state(output)['stage'] == 'complete'
    assert len(state(output)['units']) == 17
    assert not (output/'INCOMPLETE').exists()
    assert len(rows) == 175
    compare_outputs(output, reference)


def test_interrupted_fit_restarts_only_uncommitted_lead_from_scratch(run_source, tmp_path):
    output = tmp_path/'run'
    original = StubClassifier.fit
    armed = [True]

    def fail_mid_fit(self, x, y):
        count = sum(int(call[0][0, 1]) == 6 for call in StubClassifier.fit_calls)
        if int(x[0, 1]) == 6 and count == 1 and armed[0]:
            armed[0] = False
            raise RuntimeError('synthetic mid-fit interruption')
        return original(self, x, y)

    with patch.object(StubClassifier, 'fit', fail_mid_fit):
        with pytest.raises(RuntimeError, match='mid-fit interruption'):
            run(run_source, output)
        assert [unit['name'] for unit in state(output)['units']] == ['model_12']
        before = snapshot(output)
        run(run_source, output, resume=True)
    assert run_source['fits'] == [12, 6, 6, 4, 3, 2]
    assert all(snapshot(output)[name] == value for name, value in before.items() if name.startswith('models/lead_12/'))
    assert all((x[:, 0] == -1).all() and params['random_state'] == 42
               for x, y, params in StubClassifier.fit_calls)


@pytest.mark.parametrize('name', ['model_6', 'identity', 'prediction_val_6', 'evaluation'])
def test_published_uncommitted_units_are_quarantined_and_rebuilt(run_source, tmp_path, name):
    output = tmp_path/'run'
    original = baseline.write_json_atomic

    def fail_commit(path, value):
        if path.name == 'progress.json' and value['units'] and value['units'][-1]['name'] == name:
            raise OSError('synthetic unit state-commit interruption')
        original(path, value)

    with patch.object(baseline, 'write_json_atomic', fail_commit):
        with pytest.raises(OSError, match='state-commit interruption'):
            run(run_source, output)
    assert name not in {unit['name'] for unit in state(output)['units']}
    before = snapshot(output)
    committed = {path: before[path] for unit in state(output)['units'] for path in unit['files']}
    run_source['fits'].clear()
    run(run_source, output, resume=True)
    assert all(snapshot(output)[path] == value for path, value in committed.items())
    assert list((output/'.quarantine').glob('recovery-*'))
    assert run_source['fits'] == ([6, 4, 3, 2] if name == 'model_6' else [])
    assert state(output)['stage'] == 'complete'


@pytest.mark.parametrize('stage', ['save', 'prediction', 'evaluation', 'plot'])
def test_partial_stage_writes_do_not_look_complete(run_source, tmp_path, stage):
    output = tmp_path/'run'
    if stage == 'save':
        original = baseline.XGBoostBaseline.save

        def fail(self, directory):
            result = original(self, directory)
            if directory.name == 'lead_6':
                raise OSError('synthetic stage interruption')
            return result

        target, attr = baseline.XGBoostBaseline, 'save'
    elif stage == 'prediction':
        def fail(path, prediction, **kwargs):
            path.write_bytes(b'partial prediction bytes')
            raise OSError('synthetic stage interruption')
        target, attr = baseline, 'save_predictions'
    elif stage == 'evaluation':
        def fail(paths, directory, **kwargs):
            directory.mkdir()
            (directory/'results.csv').write_text('partial results')
            raise OSError('synthetic stage interruption')
        target, attr = baseline, 'evaluate_files'
    else:
        def fail(rows, path, **kwargs):
            path.write_bytes(b'partial png bytes')
            raise OSError('synthetic stage interruption')
        target, attr = plots, 'plot_results'
    with patch.object(target, attr, fail):
        with pytest.raises(OSError, match='stage interruption'):
            run(run_source, output)
    assert (output/'INCOMPLETE').exists()
    assert state(output)['stage'] == 'running'
    if stage in ('evaluation', 'plot'):
        assert not (output/'evaluation').exists()
    run_source['fits'].clear()
    run(run_source, output, resume=True)
    assert run_source['fits'] == ([6, 4, 3, 2] if stage == 'save' else [])
    assert list((output/'.quarantine').glob('recovery-*'))
    assert state(output)['stage'] == 'complete'


def test_complete_resume_is_read_only_and_preserves_return_interface(run_source, tmp_path):
    output = tmp_path/'run'
    fresh_rows = run(run_source, output)
    before = snapshot(output)
    with patch.object(baseline.XGBoostBaseline, 'fit', side_effect=AssertionError('refit')), \
            patch.object(baseline.XGBoostBaseline, 'predict_proba', side_effect=AssertionError('repredict')), \
            patch.object(baseline, 'evaluate_files', side_effect=AssertionError('reevaluate')), \
            patch.object(baseline, 'write_json_atomic', side_effect=AssertionError('rewrite')):
        rows = run(run_source, output, resume=True)
    assert len(rows) == len(fresh_rows)
    for a, b in zip(rows, fresh_rows):
        assert {key: value for key, value in a.items() if key != 'value'} == {key: value for key, value in b.items() if key != 'value'}
        np.testing.assert_allclose(a['value'], b['value'], equal_nan=True)
    assert snapshot(output) == before


@pytest.mark.parametrize('boundary', ['complete_commit', 'marker_unlink', 'missing_marker'])
def test_completion_and_marker_boundaries_are_recoverable(run_source, tmp_path, boundary):
    output = tmp_path/'run'
    if boundary == 'missing_marker':
        stop_after(run_source, output, 6)
        (output/'INCOMPLETE').unlink()
        original = baseline._continue_baseline

        def observe(*args):
            assert (output/'INCOMPLETE').exists()
            return original(*args)

        with patch.object(baseline, '_continue_baseline', observe):
            run(run_source, output, resume=True)
    else:
        if boundary == 'complete_commit':
            original = baseline.write_json_atomic

            def fail(path, value):
                if path.name == 'progress.json' and value['stage'] == 'complete':
                    raise OSError('synthetic finalization interruption')
                original(path, value)
            target, attr = baseline, 'write_json_atomic'
        else:
            original = Path.unlink

            def fail(path, *args, **kwargs):
                if path.name == 'INCOMPLETE':
                    raise OSError('synthetic finalization interruption')
                original(path, *args, **kwargs)
            target, attr = Path, 'unlink'
        with patch.object(target, attr, fail):
            with pytest.raises(OSError, match='finalization interruption'):
                run(run_source, output)
        before = snapshot(output)
        with patch.object(baseline.XGBoostBaseline, 'fit', side_effect=AssertionError('refit')), \
                patch.object(baseline.XGBoostBaseline, 'predict_proba', side_effect=AssertionError('repredict')):
            run(run_source, output, resume=True)
        assert all(snapshot(output)[name] == observation for name, observation in before.items()
                   if name not in ('progress.json', 'INCOMPLETE'))
    assert state(output)['stage'] == 'complete'
    assert not (output/'INCOMPLETE').exists()


@pytest.mark.parametrize('change', ['seed', 'policy', 'feature_bytes', 'cache_metadata', 'dependencies', 'code'])
def test_changed_inputs_or_settings_rejected_without_output_mutation(run_source, tmp_path, change):
    output = tmp_path/'run'
    stop_after(run_source, output, 1)
    before = snapshot(output)
    kwargs = {}
    if change == 'seed':
        kwargs['seed'] = 43
    elif change == 'policy':
        kwargs['threshold_policy'] = 'shared-12'
    elif change == 'feature_bytes':
        path = run_source['cache']/'train_12.npz'
        with np.load(path, allow_pickle=False) as saved:
            values = {key: saved[key] for key in saved.files}
        values['features'][0, 2] += 1
        np.savez_compressed(path, **values)
    elif change == 'cache_metadata':
        path = run_source['cache']/'cache.json'
        path.write_text(path.read_text()+'\n')
    original = baseline._baseline_provenance

    def changed(*args):
        value = original(*args)
        if change == 'dependencies':
            value['dependency_versions']['xgboost'] = 'changed'
        elif change == 'code':
            value['implementation_sha256']['src/evaluation/results.py'] = 'f'*64
        return value

    with patch.object(baseline, '_baseline_provenance', changed):
        with pytest.raises(ValueError, match='provenance mismatch'):
            run(run_source, output, resume=True, **kwargs)
    assert snapshot(output) == before


@pytest.mark.parametrize('artifact', ['model', 'index', 'config', 'prediction', 'evaluation', 'plot'])
@pytest.mark.parametrize('damage', ['missing', 'corrupt'])
def test_committed_artifact_damage_is_not_silently_recomputed(run_source, tmp_path, artifact, damage):
    output = tmp_path/'run'
    run(run_source, output)
    names = dict(model='models/lead_12/label_0.json', index='models/index.json', config='config.json',
                 prediction='predictions/val_12.npz', evaluation='evaluation/results.csv',
                 plot='evaluation/auroc_vs_leads.png')
    path = output/names[artifact]
    if damage == 'missing':
        path.unlink()
    else:
        path.write_bytes(b'corrupt committed artifact')
    before = snapshot(output)
    with pytest.raises(ValueError, match='artifact missing or hash mismatch'):
        run(run_source, output, resume=True)
    assert snapshot(output) == before


@pytest.mark.parametrize('mutation', ['duplicate', 'gap', 'traversal', 'complete', 'version', 'plan', 'details'])
def test_bad_state_is_rejected_before_recovery(run_source, tmp_path, mutation):
    output = tmp_path/'run'
    stop_after(run_source, output, 1)
    value = state(output)
    if mutation == 'duplicate':
        value['units'].append(copy.deepcopy(value['units'][0]))
    elif mutation == 'gap':
        value['units'][0]['name'] = 'model_6'
    elif mutation == 'traversal':
        value['units'][0]['files'] = {'../outside': 'f'*64}
    elif mutation == 'complete':
        value['stage'] = 'complete'
    elif mutation == 'version':
        value['version'] = True
    elif mutation == 'plan':
        value['plan'] = []
    else:
        value['units'][0]['details']['lead_count'] = 6
    durable.write_json_atomic(output/'progress.json', value)
    before = snapshot(output)
    with pytest.raises(ValueError):
        run(run_source, output, resume=True)
    assert snapshot(output) == before


@pytest.mark.parametrize('location', ['root', 'model', 'predictions', 'staging', 'symlink'])
def test_unknown_files_and_symlinks_preserved_and_rejected(run_source, tmp_path, location):
    output = tmp_path/'run'
    stop_after(run_source, output, 1)
    if location == 'root':
        path = output/'important.txt'
    elif location == 'model':
        path = output/'models/lead_12/important.txt'
    elif location == 'predictions':
        path = output/'predictions/unknown.npz'
        path.parent.mkdir()
    elif location == 'staging':
        path = output/'.staging/unit-abcdefgh/unknown.txt'
        path.parent.mkdir()
    else:
        path = output/'models/lead_12/label_0.json'
        outside = tmp_path/'outside'
        outside.write_text('keep this')
        path.unlink()
        path.symlink_to(outside)
    if location != 'symlink':
        path.write_text('keep this')
    before = snapshot(output)
    with pytest.raises(ValueError, match='Unknown|Unexpected'):
        run(run_source, output, resume=True)
    assert snapshot(output) == before


def test_baseline_lock_and_existing_directory_refusal(run_source, tmp_path):
    output = tmp_path/'run'
    stop_after(run_source, output, 1)
    before = snapshot(output)
    with durable.extraction_lock(output, workflow='baseline'):
        with pytest.raises(ValueError, match='Another baseline writer'):
            run(run_source, output, resume=True)
    assert snapshot(output) == before
    with pytest.raises(FileExistsError):
        run(run_source, output)
    assert snapshot(output) == before


def test_absent_or_legacy_state_is_not_silently_adopted(run_source, tmp_path):
    output = tmp_path/'run'
    with pytest.raises(ValueError, match='existing baseline directory'):
        run(run_source, output, resume=True)
    assert not output.exists()
    output.mkdir()
    (output/'keep.txt').write_text('legacy output')
    before = snapshot(output)
    with pytest.raises(ValueError, match='lock/state'):
        run(run_source, output, resume=True)
    assert snapshot(output) == before


def test_run_cli_forwards_resume_without_changing_policy(run_source, tmp_path, monkeypatch):
    import sys
    from scripts import run_xgboost
    output = tmp_path/'run'
    monkeypatch.setattr(sys, 'argv', ['run_xgboost.py', 'run', '--holdout', 'Ningbo', '--smoke',
                                    '--feature-dir', str(run_source['cache']), '--output-dir', str(output),
                                    '--seed', '42', '--threshold-policy', 'per-lead', '--resume'])
    with patch.object(baseline, 'run_baseline') as call:
        run_xgboost.main()
    call.assert_called_once_with(held_out_dataset='Ningbo', smoke=True, seed=42,
                                 feature_dir=run_source['cache'], output_dir=output,
                                 threshold_policy='per-lead', resume=True)
    assert not output.exists()


def test_real_xgboost_resume_matches_fresh_probabilities(run_source, tmp_path, monkeypatch):
    xgboost = pytest.importorskip('xgboost')
    monkeypatch.setattr(baseline, '_xgb_classifier', lambda: xgboost.XGBClassifier)
    reference, output = tmp_path/'native-reference', tmp_path/'native-resumed'
    run(run_source, reference)
    stop_after(run_source, output, 1)
    run_source['fits'].clear()
    run(run_source, output, resume=True)
    assert run_source['fits'] == [6, 4, 3, 2]
    compare_outputs(output, reference, exact_metadata=False)


@pytest.mark.parametrize('change', ['experiment', 'records', 'truth'])
def test_saved_prediction_semantics_checked_even_with_matching_hash(run_source, tmp_path, change):
    output = tmp_path/'run'
    stop_after(run_source, output, 16)
    path = output/'predictions/val_12.npz'
    with np.load(path, allow_pickle=False) as saved:
        values = {key: saved[key] for key in saved.files}
    if change == 'experiment':
        info = json.loads(str(values['metadata'].item()))
        info['experiment']['seed'] = 43
        values['metadata'] = np.asarray(json.dumps(info))
    elif change == 'records':
        values['record_key'] = values['record_key'][::-1]
    else:
        values['y_true'][0, 0] = 1-values['y_true'][0, 0]
    np.savez_compressed(path, **values)
    value = state(output)
    unit = next(unit for unit in value['units'] if unit['name'] == 'prediction_val_12')
    unit['files']['predictions/val_12.npz'] = baseline.sha256_file(path)
    durable.write_json_atomic(output/'progress.json', value)
    before = snapshot(output)
    with pytest.raises(ValueError):
        run(run_source, output, resume=True)
    assert snapshot(output) == before


@pytest.mark.parametrize('change', ['seed', 'support', 'constant'])
def test_bundle_semantics_checked_even_with_matching_hash(run_source, tmp_path, change):
    output = tmp_path/'run'
    stop_after(run_source, output, 1)
    path = output/'models/lead_12/bundle.json'
    info = json.loads(path.read_text())
    if change == 'seed':
        info['seed'] = 43
    elif change == 'support':
        info['support'][0]['n_observed'] = 1
    else:
        info['models'][3]['constant'] = 1.0
    path.write_text(json.dumps(info))
    value = state(output)
    value['units'][0]['files']['models/lead_12/bundle.json'] = baseline.sha256_file(path)
    value['units'][0]['details']['bundle_sha256'] = baseline.sha256_file(path)
    durable.write_json_atomic(output/'progress.json', value)
    before = snapshot(output)
    with pytest.raises(ValueError, match='seed/support/version mismatch|fallback differs'):
        run(run_source, output, resume=True)
    assert snapshot(output) == before


@pytest.mark.parametrize('change', ['policy', 'split', 'coverage', 'plot'])
def test_saved_evaluation_semantics_checked_even_with_matching_hash(run_source, tmp_path, change):
    import csv
    output = tmp_path/'run'
    run(run_source, output)
    if change == 'policy':
        path = output/'evaluation/evaluation.json'
        info = json.loads(path.read_text())
        info['threshold_policy'] = 'shared-12'
        path.write_text(json.dumps(info))
    elif change == 'plot':
        path = output/'evaluation/auroc_vs_leads.png'
        path.write_bytes(b'not a PNG image')
    else:
        path = output/'evaluation/results.csv'
        with path.open(newline='') as stream:
            reader = csv.DictReader(stream)
            columns, rows = reader.fieldnames, list(reader)
        if change == 'split':
            rows[0]['evaluation_split'] = 'val'
        else:
            rows.pop()
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    value = state(output)
    relative = path.relative_to(output).as_posix()
    value['units'][-1]['files'][relative] = baseline.sha256_file(path)
    durable.write_json_atomic(output/'progress.json', value)
    before = snapshot(output)
    with pytest.raises(ValueError):
        run(run_source, output, resume=True)
    assert snapshot(output) == before


def test_invalid_png_returned_without_plot_error_is_not_committed(run_source, tmp_path):
    output = tmp_path/'run'

    def invalid_plot(rows, path, **kwargs):
        path.write_bytes(b'partial image without an exception')

    with patch.object(plots, 'plot_results', invalid_plot):
        with pytest.raises(ValueError, match='not a valid PNG'):
            run(run_source, output)
    assert len(state(output)['units']) == 16
    assert not (output/'evaluation').exists()
    run_source['fits'].clear()
    run(run_source, output, resume=True)
    assert run_source['fits'] == []
    assert state(output)['stage'] == 'complete'


def test_feature_directory_relocation_preserves_compatibility(run_source, tmp_path):
    import shutil
    output = tmp_path/'run'
    stop_after(run_source, output, 1)
    relocated = tmp_path/'relocated-features'
    shutil.copytree(run_source['cache'], relocated)
    run_source['cache'] = relocated
    run(run_source, output, resume=True)
    assert state(output)['stage'] == 'complete'
    assert str(tmp_path) not in (output/'progress.json').read_text()
