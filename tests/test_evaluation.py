"""Person F verification with real frozen memberships, SYNTHETIC probabilities.

No raw ECG or model inference is performed by this suite.
"""
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data.splits import label_columns, load_rotation
from src.evaluation.results import (align_predictions, evaluate_files, experiment_metadata,
                                    load_predictions, save_predictions, LEAD_COUNTS, _rotation)
from src.evaluation.robustness import delta_auroc


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        (self.root / 'checkpoint').write_bytes(b'SYNTHETIC fixture, not a real model')
        (self.root / 'config.yaml').write_text('seed: 42\n')
        self.meta = experiment_metadata(architecture='rescnn', training_strategy='standard',
                                       held_out_dataset='Ningbo', seed=42, smoke=True,
                                       checkpoint=self.root / 'checkpoint', config=self.root / 'config.yaml')
        self.rotation = load_rotation('Ningbo', smoke=True)
        self.paths = []
        for split in ('val', 'test'):
            rows = self.rotation[self.rotation.split == split]
            y = rows[label_columns()].to_numpy(dtype=float)
            for lead in LEAD_COUNTS:
                # Reversed IDs exercise alignment rather than relying on loader order.
                p = .1 + .3 * y if lead == 12 else np.full_like(y, .5)
                prediction = dict(record_key=rows.record_key.to_numpy()[::-1],
                                  record_id=rows.record_id.to_numpy(dtype=str)[::-1],
                                  dataset_id=rows.dataset.to_numpy(dtype=str)[::-1],
                                  y_true=y[::-1], y_prob=p[::-1],
                                  label_mask=np.ones_like(y)[::-1], lead_count=lead)
                path = self.root / f'{split}_{lead}.npz'
                save_predictions(path, prediction, split=split, experiment=self.meta)
                self.paths.append(path)

    def rewrite(self, path, mutate):
        with np.load(path, allow_pickle=False) as archive:
            values = {k: archive[k] for k in archive.files}
        mutate(values)
        np.savez_compressed(path, **values)

    def run_eval(self, policy='shared-12'):
        return evaluate_files(self.paths, self.root / 'results', threshold_policy=policy)

    def test_roundtrip_alignment_and_exact_known_scores(self):
        pred = load_predictions(self.paths[0])
        aligned = align_predictions(pred, self.rotation)
        expected = self.rotation[self.rotation.split == 'val']
        np.testing.assert_array_equal(aligned['record_key'], expected.record_key)
        np.testing.assert_array_equal(aligned['y_true'], expected[label_columns()].to_numpy(dtype=float))
        rows = self.run_eval()
        values = {(r['lead_count'], r['diagnosis'], r['metric']): r['value'] for r in rows}
        for diagnosis in label_columns() + ['macro']:
            self.assertEqual(values[12, diagnosis, 'auroc'], 1.)
            self.assertEqual(values[6, diagnosis, 'auroc'], .5)
            self.assertEqual(values[6, diagnosis, 'delta_auroc'], -.5)
        with (self.root / 'results/results.csv').open(newline='') as stream:
            saved = list(csv.DictReader(stream))
        self.assertEqual(len(saved), len(rows))
        self.assertEqual(saved[0]['evaluation_split'], 'test')
        self.assertEqual(saved[0]['threshold_policy'], 'shared-12')
        self.assertEqual(saved[0]['checkpoint_sha256'], self.meta['checkpoint_sha256'])
        self.assertEqual(saved[0]['config_sha256'], self.meta['config_sha256'])
        f1_rows = [row for row in saved if row['metric'] == 'f1']
        self.assertTrue(f1_rows)
        self.assertTrue(all(row['threshold_source'] == 'val' for row in f1_rows))
        meta = json.loads((self.root / 'results/evaluation.json').read_text())
        self.assertEqual(meta['n_test'], 150)
        self.assertEqual(meta['n_validation'], 150)
        self.assertEqual(meta['threshold_policy'], 'shared-12')
        self.assertEqual(meta['thresholds']['12'], meta['thresholds']['2'])
        self.assertEqual(meta['prediction_files'][0]['sha256'], hashlib.sha256(self.paths[0].read_bytes()).hexdigest())

    def test_per_lead_policy_and_determinism(self):
        self.run_eval('per-lead')
        meta = json.loads((self.root / 'results/evaluation.json').read_text())
        self.assertEqual(meta['thresholds']['6'], [.5] * 4)
        self.assertNotEqual(meta['thresholds']['12'], meta['thresholds']['6'])
        evaluate_files(list(reversed(self.paths)), self.root / 'again', threshold_policy='per-lead')
        self.assertEqual((self.root / 'results/results.csv').read_bytes(), (self.root / 'again/results.csv').read_bytes())

    def test_test_scores_cannot_change_validation_thresholds(self):
        self.run_eval()
        before = json.loads((self.root / 'results/evaluation.json').read_text())['thresholds']
        for path in self.paths[5:]:
            self.rewrite(path, lambda v: v.update(y_prob=1 - v['y_prob']))
        evaluate_files(self.paths, self.root / 'changed_test', threshold_policy='shared-12')
        after = json.loads((self.root / 'changed_test/evaluation.json').read_text())['thresholds']
        self.assertEqual(before, after)

    def test_missing_extra_duplicate_and_train_ids_rejected(self):
        original = self.paths[0].read_bytes()
        cases = [lambda v: v.update(record_key=v['record_key'][1:], y_true=v['y_true'][1:],
                                    y_prob=v['y_prob'][1:], label_mask=v['label_mask'][1:]),
                 lambda v: v['record_key'].__setitem__(0, 'Ningbo/fake_record'),
                 lambda v: v['record_key'].__setitem__(0, v['record_key'][1]),
                 lambda v: v['record_key'].__setitem__(0, self.rotation[self.rotation.split == 'train'].record_key.iloc[0])]
        for mutate in cases:
            with self.subTest(mutate=mutate):
                self.paths[0].write_bytes(original)
                self.rewrite(self.paths[0], mutate)
                with self.assertRaises(ValueError):
                    self.run_eval()
                self.assertFalse((self.root / 'results').exists())

    def test_wrong_labels_masks_and_scores_rejected(self):
        original = self.paths[0].read_bytes()
        for mutate in [lambda v: v['y_true'].__setitem__((0, 0), 1-v['y_true'][0, 0]),
                       lambda v: v['record_id'].__setitem__(0, 'wrong_record'),
                       lambda v: v['dataset_id'].__setitem__(0, 'wrong_dataset'),
                       lambda v: v['label_mask'].__setitem__((0, 0), 0),
                       lambda v: v['y_prob'].__setitem__((0, 0), np.nan),
                       lambda v: v['y_prob'].__setitem__((0, 0), 2.)]:
            self.paths[0].write_bytes(original)
            self.rewrite(self.paths[0], mutate)
            with self.assertRaises(ValueError):
                self.run_eval()

    def test_wrong_label_order_rejected(self):
        def mutate(v):
            meta = json.loads(str(v['metadata']))
            meta['label_names'] = meta['label_names'][::-1]
            v['metadata'] = json.dumps(meta)
        self.rewrite(self.paths[0], mutate)
        with self.assertRaisesRegex(ValueError, 'label'):
            self.run_eval()

    def test_mixed_checkpoint_config_seed_smoke_split_rejected(self):
        original = self.paths[0].read_bytes()
        for key, value in [('checkpoint_sha256', 'a'*64), ('seed', 7), ('smoke', False)]:
            self.paths[0].write_bytes(original)
            def mutate(v):
                meta = json.loads(str(v['metadata']))
                meta['experiment'][key] = value
                v['metadata'] = json.dumps(meta)
            self.rewrite(self.paths[0], mutate)
            with self.assertRaisesRegex(ValueError, 'Mixed'):
                self.run_eval()

    def test_incomplete_or_duplicate_lead_files_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_files(self.paths[:-1], self.root/'bad', threshold_policy='shared-12')
        with self.assertRaises(ValueError):
            evaluate_files(self.paths[:-1] + [self.paths[0]], self.root/'bad', threshold_policy='shared-12')
        with self.assertRaises(ValueError):
            self.run_eval('automatic')

    def test_prediction_and_result_overwrite_rejected(self):
        with self.assertRaises(FileExistsError):
            pred = load_predictions(self.paths[0])
            pred['lead_count'] = 12
            save_predictions(self.paths[0], pred, split='val', experiment=self.meta)
        self.run_eval()
        with self.assertRaises(FileExistsError):
            self.run_eval()

    def test_all_frozen_rotations_pass_read_only_isolation_checks(self):
        for held in ('Ningbo', 'PTB-XL', 'Georgia', 'Chapman-Shaoxing'):
            for smoke in (True, False):
                frame = _rotation(dict(self.meta, held_out_dataset=held, smoke=smoke))
                self.assertEqual(set(frame.loc[frame.split == 'test', 'dataset']), {held})

    def test_cli_and_plot_regeneration(self):
        result = subprocess.run([sys.executable, '-m', 'scripts.evaluate', '--predictions',
                                 *map(str, self.paths), '--output-dir', str(self.root/'cli'),
                                 '--threshold-policy', 'shared-12'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        figure = self.root / 'cli/auroc_vs_leads.png'
        self.assertGreater(figure.stat().st_size, 1000)
        csv_before = (self.root / 'cli/results.csv').read_bytes()
        result = subprocess.run([sys.executable, '-m', 'scripts.evaluate', '--plot-only', str(self.root/'cli')],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(csv_before, (self.root / 'cli/results.csv').read_bytes())

    def test_actual_trainer_prediction_adapter(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch unavailable; run on Mac to verify actual Trainer.predict adapter')
        from src.training.trainer import Trainer
        from src.training.losses import build_multilabel_loss

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(12, 4)
            def forward(self, x):
                return self.fc(x.mean(dim=-1))

        torch.manual_seed(3)
        model = Model()
        trainer = Trainer(model=model, optimizer=torch.optim.SGD(model.parameters(), lr=.01),
                          criterion=build_multilabel_loss(), device='cpu')
        paths = []
        for split in ('val', 'test'):
            rows = self.rotation[self.rotation.split == split]
            batch = dict(waveform=torch.randn(len(rows), 12, 32),
                         labels=torch.tensor(rows[label_columns()].to_numpy(dtype=float), dtype=torch.float32),
                         record_key=rows.record_key.tolist(),
                         record_id=rows.record_id.tolist(),
                         dataset_id=rows.dataset.tolist())
            for lead in LEAD_COUNTS:
                prediction = trainer.predict([batch], lead_count=lead)
                path = self.root / f'trainer_{split}_{lead}.npz'
                save_predictions(path, prediction, split=split, experiment=self.meta)
                paths.append(path)
        results = evaluate_files(paths, self.root / 'trainer_results', threshold_policy='shared-12')
        self.assertTrue(any(r['metric'] == 'f1' for r in results))

    def test_safe_archive_no_pickle_and_missing_identity(self):
        self.rewrite(self.paths[0], lambda v: v.update(record_key=np.array([None] * 150, dtype=object)))
        with self.assertRaises(ValueError):
            load_predictions(self.paths[0])


class RobustnessTests(unittest.TestCase):
    def row(self, lead, value):
        return dict(architecture='waveform_transformer', training_strategy='standard', held_out_dataset='Ningbo',
                    diagnosis='macro', seed=42, metric='auroc', lead_count=lead, value=value)

    def test_sign_nan_and_runs_not_pooled(self):
        rows = delta_auroc([self.row(12, .9), self.row(6, .8), self.row(2, float('nan'))])
        self.assertAlmostEqual(rows[1]['value'], -.1)
        self.assertTrue(np.isnan(rows[2]['value']))
        with self.assertRaises(ValueError):
            delta_auroc([self.row(6, .8)])
        with self.assertRaises(ValueError):
            delta_auroc([self.row(12, .8), self.row(12, .8)])
        with self.assertRaises(ValueError):
            delta_auroc([self.row(12, float('inf'))])


if __name__ == '__main__':
    unittest.main()
