"""Both resume commands connected through new-style caches; synthetic ECGs only."""
from unittest.mock import patch

import pytest

from src.baselines import xgboost_baseline as baseline
from src.evaluation import results
from test_xgboost_baseline import StubClassifier
from test_xgboost_extraction_progress import source
from test_xgboost_extraction_resume import snapshot


def test_extract_and_baseline_resume_share_verified_new_style_cache(source, tmp_path, monkeypatch):
    cache, output = tmp_path/'features', tmp_path/'baseline'
    extraction = dict(held_out_dataset='Ningbo', smoke=True,
                      data_root='unused_synthetic_root', output_dir=cache, chunk_size=2)
    source['control']['fail_at'] = 3
    with pytest.raises(RuntimeError, match='read interruption'):
        baseline.extract_cache(**extraction)
    source['control']['fail_at'] = None
    source['calls'].clear()
    baseline.extract_cache(**extraction, resume=True)
    assert source['calls'] == source['rotation'].record_key.tolist()[2:]
    cache_before = snapshot(cache)

    monkeypatch.setattr(results, '_rotation', lambda experiment: source['rotation'])
    monkeypatch.setattr(baseline, '_xgb_classifier', lambda: StubClassifier)
    monkeypatch.setattr(StubClassifier, 'fit_calls', [])
    fits = []
    original_fit = baseline.XGBoostBaseline.fit

    def track_fit(self, x, y, label_mask=None):
        # All-lead RMS is nonzero; use the shared stage order to track model fits.
        fits.append(len(x))
        return original_fit(self, x, y, label_mask)

    monkeypatch.setattr(baseline.XGBoostBaseline, 'fit', track_fit)
    kwargs = dict(held_out_dataset='Ningbo', smoke=True, seed=42,
                  feature_dir=cache, output_dir=output, threshold_policy='per-lead')
    original_commit = baseline.write_json_atomic

    def stop_after_first_model(path, value):
        original_commit(path, value)
        if path.name == 'progress.json' and len(value['units']) == 1:
            raise RuntimeError('synthetic baseline interruption')

    with patch.object(baseline, 'write_json_atomic', stop_after_first_model):
        with pytest.raises(RuntimeError, match='baseline interruption'):
            baseline.run_baseline(**kwargs)
    assert fits == [5]
    first_model = {name: value for name, value in snapshot(output).items()
                   if name.startswith('models/lead_12/')}
    fits.clear()
    rows = baseline.run_baseline(**kwargs, resume=True)
    assert fits == [5, 5, 5, 5]  # Four pending leads, not all five again.
    assert all(snapshot(output)[name] == value for name, value in first_model.items())
    assert len(rows) == 175
    assert snapshot(cache) == cache_before
    completed = snapshot(output)
    with patch.object(baseline.XGBoostBaseline, 'fit', side_effect=AssertionError('refit')), \
            patch.object(baseline.XGBoostBaseline, 'predict_proba', side_effect=AssertionError('repredict')), \
            patch.object(baseline, 'evaluate_files', side_effect=AssertionError('reevaluate')):
        assert len(baseline.run_baseline(**kwargs, resume=True)) == len(rows)
    assert snapshot(output) == completed
    assert snapshot(cache) == cache_before
