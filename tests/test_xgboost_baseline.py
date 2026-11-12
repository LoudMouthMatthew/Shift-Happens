"""Synthetic baseline verification; no raw ECG or real performance claims."""
import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.baselines.features import extract_features, feature_names
from src.baselines.xgboost_baseline import (XGBoostBaseline, _save_features, cache_metadata,
                                           read_features, run_baseline, extract_cache, check_reload_predictions, RELOAD_ATOL)
from src.data.splits import label_columns, load_rotation
from src.evaluation.results import LEAD_COUNTS


class FeatureTests(unittest.TestCase):
    def setUp(self):
        t = np.arange(1000)/500
        self.x = np.tile(np.sin(2*np.pi*10*t), (12, 1))
        self.mask = np.ones(1000, dtype=bool)

    def test_known_stats_spectral_band_and_order(self):
        values = extract_features(self.x, self.mask).reshape(12, 10)
        self.assertEqual(len(feature_names()), 120)
        self.assertEqual(feature_names()[0], 'I/std')
        self.assertEqual(feature_names()[10], 'II/std')
        self.assertEqual(feature_names()[-1], 'V6/power_15_40')
        self.assertAlmostEqual(values[0, 0], np.sqrt(.5), places=6)
        self.assertAlmostEqual(values[0, 1], np.sqrt(.5), places=6)
        self.assertGreater(values[0, 8], .99)  # 10Hz energy falls in [5,15).
        self.assertLess(values[0, 7], .001)
        self.assertLess(values[0, 9], .001)

    def test_padding_is_excluded_and_input_unchanged(self):
        original = self.x.copy()
        padded = np.pad(self.x, ((0, 0), (0, 4000)), constant_values=1e6)
        mask = np.arange(5000) < 1000
        np.testing.assert_array_equal(extract_features(self.x, self.mask), extract_features(padded, mask))
        np.testing.assert_array_equal(original, self.x)

    def test_zero_energy_and_dropped_channels(self):
        values = extract_features(np.zeros_like(self.x), self.mask)
        np.testing.assert_array_equal(values, np.zeros(120))
        self.x[2:] = 0
        values = extract_features(self.x, self.mask).reshape(12, 10)
        np.testing.assert_array_equal(values[2:], np.zeros((10, 10)))
        self.assertGreater(values[1, 0], 0)

    def test_signed_zero_from_multiplicative_mask_has_no_crossings(self):
        # This reproduces E's multiplication: negative samples become -0.0.
        masked = self.x.copy()
        masked[2:] *= 0.0
        self.assertTrue(np.signbit(masked[2:]).any())
        actual = extract_features(masked, self.mask).reshape(12, 10)
        np.testing.assert_array_equal(actual[2:], np.zeros((10, 10)))
        positive_zero = masked.copy()
        positive_zero[positive_zero == 0] = 0.0
        np.testing.assert_array_equal(extract_features(masked, self.mask),
                                      extract_features(positive_zero, self.mask))

    def test_bad_shapes_masks_sampling_and_nonfinite(self):
        cases = [(self.x[:11], self.mask, 500), (self.x, self.mask[:-1], 500),
                 (self.x, np.zeros(1000), 500), (self.x, self.mask, 50),
                 (self.x, self.mask, np.nan), (self.x, np.full(1000, .5), 500),
                 (self.x, np.arange(1000) % 2, 500), (self.x * np.nan, self.mask, 500)]
        for x, mask, fs in cases:
            with self.subTest(fs=fs):
                with self.assertRaises(ValueError):
                    extract_features(x, mask, sample_rate_hz=fs)


class StubClassifier:
    """Records the orchestration's training inputs; NOT a substitute XGBoost test."""
    fit_calls = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def fit(self, x, y):
        self.fit_calls.append((x.copy(), y.copy(), dict(self.kwargs)))
        self.probability = float(y.mean())
        return self

    def predict_proba(self, x):
        return np.tile([1-self.probability, self.probability], (len(x), 1))

    def save_model(self, path):
        Path(path).write_text(json.dumps(dict(probability=self.probability)))

    def load_model(self, path):
        self.probability = json.loads(Path(path).read_text())['probability']

    def set_params(self, **kwargs):
        self.kwargs.update(kwargs)


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.rotation = load_rotation('Ningbo', smoke=True)
        self.meta = cache_metadata('Ningbo', True)
        self.cache = self.root/'features'
        self.cache.mkdir()
        self.train_x = None
        rng = np.random.default_rng(7)
        for split in ('train', 'val', 'test'):
            rows = self.rotation[self.rotation.split == split]
            for lead in LEAD_COUNTS:
                # Mark split identity in synthetic feature 0 to detect leakage.
                x = rng.normal(size=(len(rows), 120)).astype(np.float32)
                x[:, 0] = {'train': -1., 'val': 0., 'test': 1.}[split]
                x[:, 1] = float(lead)  # prove each lead-specific model fits its matching train cache
                if split == 'train' and lead == 12: self.train_x = x.copy()
                _save_features(self.cache/f'{split}_{lead}.npz', x, rows,
                               dict(self.meta, split=split, lead_count=lead))
        (self.cache/'cache.json').write_text(json.dumps(self.meta))

    def run_stub(self):
        return run_baseline(held_out_dataset='Ningbo', smoke=True, seed=42,
                            feature_dir=self.cache, output_dir=self.root/'run', threshold_policy='per-lead')

    def test_exact_cache_alignment_and_wrong_provenance(self):
        x, aligned = read_features(self.cache/'train_12.npz', self.rotation, self.meta, split='train', lead_count=12)
        np.testing.assert_array_equal(x, self.train_x)
        self.assertEqual(len(aligned['record_key']), 700)
        with self.assertRaises(ValueError):
            read_features(self.cache/'test_12.npz', self.rotation, self.meta, split='val', lead_count=12)
        with self.assertRaises(ValueError):
            read_features(self.cache/'train_12.npz', self.rotation, dict(self.meta, feature_version='changed'), split='train', lead_count=12)

    def rewrite(self, name, mutate):
        path = self.cache/name
        with np.load(path, allow_pickle=False) as saved:
            values = {key: saved[key] for key in saved.files}
        mutate(values)
        np.savez_compressed(path, **values)

    def test_duplicate_keys_labels_masks_and_nonfinite_rejected(self):
        path = self.cache/'train_12.npz'
        original = path.read_bytes()
        for mutate in [lambda v: v['record_key'].__setitem__(0, v['record_key'][1]),
                       lambda v: v['y_true'].__setitem__((0, 0), 1-v['y_true'][0, 0]),
                       lambda v: v['label_mask'].__setitem__((0, 0), 0),
                       lambda v: v['features'].__setitem__((0, 0), np.nan)]:
            path.write_bytes(original)
            self.rewrite('train_12.npz', mutate)
            with self.assertRaises(ValueError):
                read_features(path, self.rotation, self.meta, split='train', lead_count=12)

    def test_shuffled_feature_rows_align(self):
        self.rewrite('train_12.npz', lambda v: v.update({key:v[key][::-1] for key in ('features','record_key','record_id','dataset_id','y_true','label_mask')}))
        x, _ = read_features(self.cache/'train_12.npz', self.rotation, self.meta, split='train', lead_count=12)
        np.testing.assert_array_equal(x, self.train_x)

    def test_train_only_fitting_complete_pipeline_stub(self):
        StubClassifier.fit_calls = []
        with patch('src.baselines.xgboost_baseline._xgb_classifier', return_value=StubClassifier):
            rows = self.run_stub()
        self.assertEqual(len(StubClassifier.fit_calls), 4 * len(LEAD_COUNTS))
        seen_leads = []
        for x, y, params in StubClassifier.fit_calls:
            self.assertTrue((x[:, 0] == -1).all())
            self.assertEqual(len(x), 700)
            self.assertEqual(params['n_jobs'], 1)
            self.assertNotIn('eval_set', params)
            self.assertTrue((x[:, 1] == x[0, 1]).all())
            seen_leads.append(int(x[0, 1]))
        self.assertEqual({lead: seen_leads.count(lead) for lead in LEAD_COUNTS},
                         {lead: 4 for lead in LEAD_COUNTS})
        self.assertTrue(all(row['architecture'] == 'xgboost' and row['training_strategy'] == 'baseline' for row in rows))
        self.assertEqual({row['lead_count'] for row in rows}, set(LEAD_COUNTS))
        self.assertTrue((self.root/'run/evaluation/auroc_vs_leads.png').is_file())
        self.assertFalse((self.root/'run/INCOMPLETE').exists())
        metadata = json.loads((self.root/'run/evaluation/evaluation.json').read_text())
        self.assertEqual(metadata['n_test'], 150)
        self.assertEqual(len(metadata['prediction_files']), 10)
        config = json.loads((self.root/'run/config.json').read_text())
        self.assertEqual([item['lead_count'] for item in config['lead_models']], list(LEAD_COUNTS))
        self.assertEqual(config['baseline_interpretation'], 'separate model per lead configuration')

    def test_observed_training_labels_only(self):
        x = np.ones((6, 120))
        y = np.tile([[0, 1, 0, 1], [1, 0, 1, 0]], (3,1)).astype(float)
        mask = np.ones_like(y); mask[0, 0] = 0; y[0, 0] = np.nan
        StubClassifier.fit_calls = []
        with patch('src.baselines.xgboost_baseline._xgb_classifier', return_value=StubClassifier):
            XGBoostBaseline().fit(x, y, mask)
        self.assertEqual(len(StubClassifier.fit_calls[0][0]), 5)
        self.assertFalse(np.isnan(StubClassifier.fit_calls[0][1]).any())
        mask[:, 0] = 0
        with self.assertRaises(ValueError):
            XGBoostBaseline().fit(x, y, mask)

    def test_single_class_constants_reload_and_unfitted_rejection(self):
        x = np.ones((6, 120))
        y = np.tile([0.,1.,0.,1.],(6,1))
        model = XGBoostBaseline().fit(x, y)
        np.testing.assert_array_equal(model.predict_proba(x), y)
        model.save(self.root/'constant_model')
        reloaded = XGBoostBaseline.load(self.root/'constant_model')
        np.testing.assert_array_equal(reloaded.predict_proba(x), y)
        self.assertEqual(reloaded.support[0]['constant_probability'], 0.)
        with self.assertRaises(ValueError):
            XGBoostBaseline().predict_proba(x)
        with self.assertRaises(ValueError):
            model.predict_proba(np.zeros((2, 119)))

    def test_incomplete_and_stale_cache_rejected_before_fit(self):
        for value in (dict(self.meta, feature_version='stale'), dict(self.meta)):
            (self.cache/'cache.json').write_text(json.dumps(value))
            if value == self.meta:
                (self.cache/'INCOMPLETE').touch()
            with patch('src.baselines.xgboost_baseline._xgb_classifier') as classifier:
                with self.assertRaises(ValueError): self.run_stub()
                classifier.assert_not_called()
        self.assertFalse((self.root/'run').exists())

    def test_reload_accepts_float32_roundoff_but_rejects_larger_changes(self):
        before = np.full((3,4), .5, dtype=np.float32)
        after = before.copy()
        after[0,0] += np.finfo(np.float32).eps
        self.assertLessEqual(check_reload_predictions(before, after), RELOAD_ATOL)
        after[0,0] = .5001
        with self.assertRaises(AssertionError):
            check_reload_predictions(before, after)
        with self.assertRaises(ValueError):
            check_reload_predictions(before, np.full_like(before, np.nan))
        with self.assertRaises(ValueError):
            check_reload_predictions(before, before[:2])

    def test_model_hash_tampering_rejected(self):
        with patch('src.baselines.xgboost_baseline._xgb_classifier', return_value=StubClassifier):
            model = XGBoostBaseline().fit(self.train_x[:6], np.tile([[0,1,0,1],[1,0,1,0]],(3,1)))
            model.save(self.root/'model')
            (self.root/'model/label_0.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'hash'):
                XGBoostBaseline.load(self.root/'model')

    def test_model_parameter_metadata_tampering_rejected(self):
        with patch('src.baselines.xgboost_baseline._xgb_classifier', return_value=StubClassifier):
            model = XGBoostBaseline().fit(self.train_x[:6], np.tile([[0,1,0,1],[1,0,1,0]],(3,1)))
            model.save(self.root/'model_params')
        bundle = self.root/'model_params/bundle.json'
        info = json.loads(bundle.read_text())
        info['parameters']['max_depth'] = 99
        bundle.write_text(json.dumps(info))
        with self.assertRaisesRegex(ValueError, 'schema'):
            XGBoostBaseline.load(self.root/'model_params')

    def run_dependency_test_in_fresh_process(self, name, flag):
        # Production extraction and fitting are separate CLI processes, too.
        # Capture native crashes as a test failure instead of killing the suite.
        if os.environ.get(flag) == '1':
            return False
        completed = subprocess.run(
            [sys.executable, '-X', 'faulthandler', '-m', 'unittest', 'discover',
             '-s', 'tests', '-p', 'test_xgboost_baseline.py', '-k', name, '-v'],
            env=dict(os.environ, **{flag: '1'}), capture_output=True, text=True, timeout=120)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        return True

    def test_actual_xgboost_fit_reload_and_full_saved_pipeline(self):
        if importlib.util.find_spec('xgboost') is None:
            self.skipTest('XGBoost unavailable; install on Mac to run real fit/reload integration')
        if self.run_dependency_test_in_fresh_process('actual_xgboost_fit_reload', 'PERSON_F_XGB_TEST_CHILD'):
            return
        self.run_stub()  # Despite helper name, no patch: uses the actual XGBClassifier.
        index = json.loads((self.root/'run/models/index.json').read_text())
        self.assertEqual([item['lead_count'] for item in index['lead_models']], list(LEAD_COUNTS))
        info = json.loads((self.root/'run/models/lead_12/bundle.json').read_text())
        self.assertTrue(info['xgboost_version'])
        for entry in info['models']:
            self.assertIn('sha256', entry)
        model = XGBoostBaseline.load(self.root/'run/models/lead_12')
        scores = model.predict_proba(self.train_x)
        self.assertEqual(scores.shape, (700, 4))
        self.assertTrue(np.isfinite(scores).all())

    def test_cli_help_without_raw_data(self):
        for args in (['--help'], ['extract', '--help'], ['run', '--help']):
            completed = subprocess.run([sys.executable, '-m', 'scripts.run_xgboost', *args],
                                       capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn('usage:', completed.stdout)

    def test_actual_A_E_extraction_adapter_with_synthetic_loader(self):
        if any(importlib.util.find_spec(name) is None for name in ('torch','wfdb')):
            self.skipTest('torch/WFDB unavailable; install project loader dependencies on Mac')
        if self.run_dependency_test_in_fresh_process('actual_A_E_extraction', 'PERSON_F_EXTRACTION_TEST_CHILD'):
            return
        import torch
        t = np.arange(500)/500
        waveform = torch.tensor(np.tile(np.sin(2*np.pi*10*t),(12,1)),dtype=torch.float32)

        class SyntheticDataset:
            def __init__(self, rows, **kwargs):
                self.rows = rows
                if kwargs.get('verify_waveform_hash') is not True:
                    raise AssertionError('Hash verification must remain enabled')
            def __len__(self): return len(self.rows)
            def __getitem__(self, i):
                return dict(waveform=waveform, time_mask=torch.ones(500,dtype=torch.bool), record_key=self.rows[i]['record_key'])

        with patch('src.data.loader.ECGDataset', SyntheticDataset), contextlib.redirect_stdout(io.StringIO()):
            extract_cache(held_out_dataset='Ningbo', smoke=True, data_root='unused_synthetic_root', output_dir=self.root/'adapter')
        x, _ = read_features(self.root/'adapter/test_2.npz', self.rotation, self.meta, split='test', lead_count=2)
        self.assertGreater(x[0, 0], 0)
        self.assertGreater(x[0, 10], 0)
        np.testing.assert_array_equal(x[:, 20:], np.zeros_like(x[:, 20:]))
        self.assertEqual(len(list((self.root/'adapter').glob('*.npz'))), 15)


if __name__ == '__main__':
    unittest.main()
