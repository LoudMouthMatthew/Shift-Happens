"""Post-midterm Person B: paired bootstrap tests.

Real frozen smoke memberships, SYNTHETIC probabilities. No raw ECG, no model
inference, no network access.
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
from src.training.config import load_yaml
from src.evaluation.bootstrap import (BOOTSTRAP_COLUMNS, INTERPRETATION, MIN_BOOTSTRAP,
                                      bootstrap_arrays, draw_indices, paired_bootstrap,
                                      resample_units, write_bootstrap)
from src.evaluation.metrics import compute_metrics
from src.evaluation.results import LEAD_COUNTS, evaluate_files, experiment_metadata, save_predictions

STRENGTH = {'standard': {12: .5, 6: .3, 4: .25, 3: .2, 2: .1},
            'structured_lead_dropout': {12: .48, 6: .45, 4: .45, 3: .44, 2: .42}}
N_BOOT = MIN_BOOTSTRAP


def synthetic_probs(y, strength, seed):
    rng = np.random.default_rng(seed)
    return np.clip(strength * y + (1 - strength) * rng.random(y.shape), 0, 1)


class BundleFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.rotations = {}
        self.std = self.experiment('std', 'standard')
        self.struct = self.experiment('struct', 'structured_lead_dropout')
        self.files = {}
        for name, exp in (('std', self.std), ('struct', self.struct)):
            for s, split in enumerate(('val', 'test')):
                for lead in LEAD_COUNTS:
                    y = self.labels(split)
                    p = synthetic_probs(y, STRENGTH[exp['training_strategy']][lead],
                                        seed=1000 * (name == 'struct') + 100 * s + lead)
                    self.files[name, split, lead] = self.bundle(f'{name}/predictions/{split}_{lead}.npz',
                                                                exp, split, lead, p)

    def rotation(self, held='Ningbo'):
        if held not in self.rotations:
            self.rotations[held] = load_rotation(held, smoke=True)
        return self.rotations[held]

    def rows(self, split, held='Ningbo'):
        frame = self.rotation(held)
        return frame[frame.split == split]

    def labels(self, split, held='Ningbo'):
        return self.rows(split, held)[label_columns()].to_numpy(dtype=float)

    def experiment(self, name, strategy, *, architecture='rescnn', held='Ningbo', seed=42,
                   smoke=True, checkpoint=None, config_text='seed: 42\n'):
        run = self.root / name
        run.mkdir(parents=True, exist_ok=True)
        if checkpoint is None:
            checkpoint = run / 'checkpoint'
            checkpoint.write_bytes(f'SYNTHETIC fixture {name}'.encode())
        (run / 'config.yaml').write_text(config_text)
        return experiment_metadata(architecture=architecture, training_strategy=strategy,
                                   held_out_dataset=held, seed=seed, smoke=smoke,
                                   checkpoint=checkpoint, config=run / 'config.yaml')

    def bundle(self, relative, experiment, split, lead, p, *, held='Ningbo', order=None):
        rows = self.rows(split, held)
        y = rows[label_columns()].to_numpy(dtype=float)
        order = np.arange(len(rows)) if order is None else np.asarray(order)
        prediction = dict(record_key=rows.record_key.to_numpy(dtype=str)[order],
                          record_id=rows.record_id.to_numpy(dtype=str)[order],
                          dataset_id=rows.dataset.to_numpy(dtype=str)[order],
                          y_true=y[order], y_prob=np.asarray(p)[order],
                          label_mask=np.ones_like(y)[order], lead_count=lead)
        path = self.root / relative
        save_predictions(path, prediction, split=split, experiment=experiment)
        return path

    def rewrite(self, path, mutate):
        with np.load(path, allow_pickle=False) as archive:
            values = {k: archive[k] for k in archive.files}
        mutate(values)
        np.savez_compressed(path, **values)

    def run_boot(self, kind, reference, candidate, *, seed=7, n=N_BOOT, **kwargs):
        return paired_bootstrap(reference, candidate, kind=kind, seed=seed, n_bootstrap=n, **kwargs)

    def write(self, result, name):
        write_bootstrap(result, self.root / name)
        return (self.root / name / 'bootstrap.csv').read_bytes()

    def by_scope(self, result):
        return {(r['diagnosis'], r['metric']): r for r in result['rows']}


class PairingAndReproducibilityTests(BundleFixture):
    def test_pairs_by_record_identity_not_row_position(self):
        y = self.labels('test')
        with np.load(self.files['struct', 'test', 2], allow_pickle=False) as archive:
            p = archive['y_prob']
        perm = np.random.default_rng(11).permutation(len(y))
        permuted = self.bundle('struct/permuted_test_2.npz', self.struct, 'test', 2, p, order=perm)
        reference = self.files['std', 'test', 2]
        direct = self.run_boot('strategy', reference, self.files['struct', 'test', 2])
        shuffled = self.run_boot('strategy', reference, permuted)
        self.assertEqual(self.write(direct, 'direct'), self.write(shuffled, 'shuffled'))
        # Control: pairing the shuffled file by row position would give a different answer.
        with np.load(permuted, allow_pickle=False) as archive:
            positional = compute_metrics(y, archive['y_prob'], label_names=label_columns())
        self.assertNotAlmostEqual(positional['macro_auroc'],
                                  self.by_scope(direct)['macro', 'auroc']['candidate_value'], places=3)

    def test_fixed_seed_reproducible_and_seed_sensitive(self):
        ref, cand = self.files['std', 'test', 2], self.files['struct', 'test', 2]
        first = self.write(self.run_boot('strategy', ref, cand, seed=7), 'a')
        again = self.write(self.run_boot('strategy', ref, cand, seed=7), 'b')
        self.assertEqual(first, again)
        other = self.run_boot('strategy', ref, cand, seed=8)
        base = self.run_boot('strategy', ref, cand, seed=7)
        for x, y in zip(base['rows'], other['rows']):
            self.assertEqual(x['delta'], y['delta'])
            self.assertEqual(x['reference_value'], y['reference_value'])
        self.assertTrue(any(x['delta_ci_low'] != y['delta_ci_low']
                            for x, y in zip(base['rows'], other['rows'])))
        self.assertTrue(all(r['bootstrap_seed'] == 8 and r['experiment_seed'] == 42 for r in other['rows']))

    def test_roles_follow_metadata_and_wrong_orientation_raises(self):
        with self.assertRaisesRegex(ValueError, 'reference=standard'):
            self.run_boot('strategy', self.files['struct', 'test', 2], self.files['std', 'test', 2])
        with self.assertRaisesRegex(ValueError, 'reference=12'):
            self.run_boot('lead', self.files['std', 'test', 2], self.files['std', 'test', 12])

    def test_point_estimates_and_deltas_match_frozen_evaluator(self):
        evaluated = {}
        for name in ('std', 'struct'):
            paths = [self.files[name, s, lead] for s in ('val', 'test') for lead in LEAD_COUNTS]
            evaluate_files(paths, self.root / f'{name}_eval', threshold_policy='per-lead')
            with (self.root / f'{name}_eval/results.csv').open(newline='') as stream:
                evaluated[name] = {(int(r['lead_count']), r['diagnosis'], r['metric']): float(r['value'])
                                   for r in csv.DictReader(stream)}
        for lead in LEAD_COUNTS:
            result = self.run_boot('strategy', self.files['std', 'test', lead],
                                   self.files['struct', 'test', lead])
            for row in result['rows']:
                key = (lead, row['diagnosis'], row['metric'])
                self.assertEqual(row['reference_value'], evaluated['std'][key])
                self.assertEqual(row['candidate_value'], evaluated['struct'][key])
        for lead in (6, 4, 3, 2):
            result = self.run_boot('lead', self.files['std', 'test', 12], self.files['std', 'test', lead])
            for row in result['rows']:
                if row['metric'] == 'auroc':
                    self.assertEqual(row['delta'], evaluated['std'][lead, row['diagnosis'], 'delta_auroc'])

    def test_known_answers(self):
        y = self.labels('test')
        with np.load(self.files['std', 'test', 2], allow_pickle=False) as archive:
            same = archive['y_prob']
        twin = self.bundle('twin/test_2.npz', self.experiment('twin', 'structured_lead_dropout'),
                           'test', 2, same)
        result = self.run_boot('strategy', self.files['std', 'test', 2], twin)
        for row in result['rows']:
            self.assertEqual((row['delta'], row['delta_ci_low'], row['delta_ci_high'], row['delta_se']),
                             (0., 0., 0., 0.))
        constant = self.bundle('const/test_2.npz', self.experiment('const', 'standard'),
                               'test', 2, np.full_like(y, .5))
        perfect = self.bundle('perfect/test_2.npz', self.experiment('perfect', 'structured_lead_dropout'),
                              'test', 2, .1 + .8 * y)
        result = self.run_boot('strategy', constant, perfect)
        for row in result['rows']:
            if row['metric'] == 'auroc':
                self.assertEqual((row['reference_ci_low'], row['reference_ci_high']), (.5, .5))
                self.assertEqual((row['candidate_ci_low'], row['candidate_ci_high']), (1., 1.))
                self.assertEqual((row['delta'], row['delta_ci_low'], row['delta_ci_high']), (.5, .5, .5))
            else:
                self.assertEqual((row['candidate_ci_low'], row['candidate_ci_high']), (1., 1.))


class CompatibilityTests(BundleFixture):
    def assert_rejected(self, kind, reference, candidate):
        output = self.root / 'rejected'
        with self.assertRaises(ValueError):
            write_bootstrap(self.run_boot(kind, reference, candidate), output)
        self.assertFalse(output.exists())


    def test_architecture_comparison_and_incompatibilities(self):
        y = self.labels('test')
        p = synthetic_probs(y, .41, 77)
        shared = {
            'seed': 42,
            'training_strategy': 'standard',
            'holdout_dataset': 'Ningbo',
            'smoke': True,
            'training': {'learning_rate': 0.001, 'batch_size': 64},
            'runtime': {'git_commit': 'a' * 40},
        }
        res_cfg = dict(shared, architecture='residual_cnn', model=load_yaml('configs/rescnn.yaml')['model'])
        res_cfg['training'] = dict(shared['training'], learning_rate=0.001)
        tf_cfg = dict(shared, architecture='waveform_transformer', model=load_yaml('configs/transformer.yaml')['model'])
        tf_cfg['training'] = dict(shared['training'], learning_rate=0.0003)
        res = self.experiment('arch_res', 'standard', architecture='rescnn',
                              config_text=json.dumps(res_cfg, sort_keys=True))
        tf = self.experiment('arch_tf', 'standard', architecture='waveform_transformer',
                             config_text=json.dumps(tf_cfg, sort_keys=True))
        ref = self.bundle('arch_res/test_2.npz', res, 'test', 2, p)
        cand = self.bundle('arch_tf/test_2.npz', tf, 'test', 2, p)
        self.run_boot('architecture', ref, cand)

        with self.assertRaisesRegex(ValueError, 'reference=rescnn'):
            self.run_boot('architecture', cand, ref)
        wrong_strategy = self.experiment('arch_tf_struct', 'structured_lead_dropout',
                                         architecture='waveform_transformer',
                                         config_text=json.dumps(dict(tf_cfg, training_strategy='structured_lead_dropout'),
                                                                sort_keys=True))
        wrong_bundle = self.bundle('arch_tf_struct/test_2.npz', wrong_strategy, 'test', 2, p)
        self.assert_rejected('architecture', ref, wrong_bundle)
        bad_lr = dict(tf_cfg)
        bad_lr['training'] = dict(tf_cfg['training'], learning_rate=0.001)
        bad_lr_exp = self.experiment('arch_tf_bad_lr', 'standard', architecture='waveform_transformer',
                                     config_text=json.dumps(bad_lr, sort_keys=True))
        bad_lr_bundle = self.bundle('arch_tf_bad_lr/test_2.npz', bad_lr_exp, 'test', 2, p)
        self.assert_rejected('architecture', ref, bad_lr_bundle)

        bad_model = dict(tf_cfg)
        bad_model['model'] = dict(tf_cfg['model'], d_model=256)
        bad_model_exp = self.experiment('arch_tf_bad_model', 'standard', architecture='waveform_transformer',
                                        config_text=json.dumps(bad_model, sort_keys=True))
        bad_model_bundle = self.bundle('arch_tf_bad_model/test_2.npz', bad_model_exp, 'test', 2, p)
        self.assert_rejected('architecture', ref, bad_model_bundle)

        changed_shared = dict(tf_cfg)
        changed_shared['training'] = dict(tf_cfg['training'], batch_size=32)
        changed = self.experiment('arch_tf_changed', 'standard', architecture='waveform_transformer',
                                  config_text=json.dumps(changed_shared, sort_keys=True))
        changed_bundle = self.bundle('arch_tf_changed/test_2.npz', changed, 'test', 2, p)
        self.assert_rejected('architecture', ref, changed_bundle)

    def test_strategy_incompatibilities_rejected(self):
        y = self.labels('test')
        p = synthetic_probs(y, .4, 5)
        ref = self.files['std', 'test', 2]
        ptb = self.experiment('ptb', 'structured_lead_dropout', held='PTB-XL')
        xgb_a = self.experiment('xgb_a', 'baseline', architecture='xgboost')
        xgb_b = self.experiment('xgb_b', 'baseline', architecture='xgboost')
        cases = {
            'held_out': (ref, self.bundle('ptb/test_2.npz', ptb, 'test', 2,
                                          synthetic_probs(self.labels('test', 'PTB-XL'), .4, 5), held='PTB-XL')),
            'seed': (ref, self.bundle('s43/test_2.npz', self.experiment('s43', 'structured_lead_dropout', seed=43),
                                      'test', 2, p)),
            'smoke': (ref, self.bundle('full/test_2.npz',
                                       self.experiment('full', 'structured_lead_dropout', smoke=False),
                                       'test', 2, p)),
            'lead': (self.files['std', 'test', 12], self.files['struct', 'test', 2]),
            'architecture': (ref, self.bundle('tf/test_2.npz',
                                              self.experiment('tf', 'structured_lead_dropout',
                                                              architecture='waveform_transformer'),
                                              'test', 2, p)),
            'same_strategy': (ref, self.bundle('std2/test_2.npz', self.experiment('std2', 'standard'),
                                               'test', 2, p)),
            'xgboost_both': (self.bundle('xgb_a/test_2.npz', xgb_a, 'test', 2, p),
                             self.bundle('xgb_b/test_2.npz', xgb_b, 'test', 2, p)),
            'xgboost_one_side': (self.root / 'xgb_a/test_2.npz', self.files['struct', 'test', 2]),
            'shared_checkpoint': (ref, self.bundle('dup/test_2.npz',
                                                   self.experiment('dup', 'structured_lead_dropout',
                                                                   checkpoint=self.root / 'std/checkpoint'),
                                                   'test', 2, p)),
            'validation_split': (self.files['std', 'val', 2], self.files['struct', 'val', 2]),
        }
        for name, (reference, candidate) in cases.items():
            with self.subTest(case=name):
                self.assert_rejected('strategy', reference, candidate)

    def test_strategy_requires_matching_run_config_except_strategy(self):
        y = self.labels('test')
        p = synthetic_probs(y, .4, 31)
        shared = {
            'seed': 42,
            'training': {'learning_rate': 0.001},
            'runtime': {'git_commit': 'a' * 40},
        }
        ref_cfg = dict(shared, training_strategy='standard')
        cand_cfg = dict(shared, training_strategy='structured_lead_dropout')
        ref_exp = self.experiment('cfg_std', 'standard', config_text=json.dumps(ref_cfg, sort_keys=True))
        cand_exp = self.experiment('cfg_struct', 'structured_lead_dropout',
                                   config_text=json.dumps(cand_cfg, sort_keys=True))
        ref = self.bundle('cfg_std/test_2.npz', ref_exp, 'test', 2, p)
        cand = self.bundle('cfg_struct/test_2.npz', cand_exp, 'test', 2, p)
        self.run_boot('strategy', ref, cand)

        changed_lr = dict(cand_cfg)
        changed_lr['training'] = {'learning_rate': 0.003}
        lr_exp = self.experiment('cfg_lr', 'structured_lead_dropout',
                                 config_text=json.dumps(changed_lr, sort_keys=True))
        lr_bundle = self.bundle('cfg_lr/test_2.npz', lr_exp, 'test', 2, p)
        self.assert_rejected('strategy', ref, lr_bundle)

        changed_commit = dict(cand_cfg)
        changed_commit['runtime'] = {'git_commit': 'b' * 40}
        commit_exp = self.experiment('cfg_commit', 'structured_lead_dropout',
                                     config_text=json.dumps(changed_commit, sort_keys=True))
        commit_bundle = self.bundle('cfg_commit/test_2.npz', commit_exp, 'test', 2, p)
        self.assert_rejected('strategy', ref, commit_bundle)

    def test_lead_incompatibilities_rejected(self):
        p = synthetic_probs(self.labels('test'), .3, 9)
        other_config = self.experiment('cfg', 'standard', checkpoint=self.root / 'std/checkpoint',
                                       config_text='seed: 42\nnote: different\n')
        cases = {
            'different_checkpoint': (self.files['std', 'test', 12], self.files['struct', 'test', 2]),
            'different_config': (self.files['std', 'test', 12],
                                 self.bundle('cfg/test_2.npz', other_config, 'test', 2, p)),
            'reference_not_12': (self.files['std', 'test', 6], self.files['std', 'test', 2]),
            'both_12': (self.files['std', 'test', 12], self.files['std', 'test', 12]),
            'both_2': (self.files['std', 'test', 2], self.files['std', 'test', 2]),
            'validation_split': (self.files['std', 'val', 12], self.files['std', 'val', 2]),
        }
        for name, (reference, candidate) in cases.items():
            with self.subTest(case=name):
                self.assert_rejected('lead', reference, candidate)

    def test_record_label_and_mask_mismatches_rejected(self):
        target = self.files['struct', 'test', 2]
        original = target.read_bytes()
        train_key = self.rows('train').record_key.iloc[0]
        cases = {
            'missing_record': lambda v: v.update(record_key=v['record_key'][1:], record_id=v['record_id'][1:],
                                                 dataset_id=v['dataset_id'][1:], y_true=v['y_true'][1:],
                                                 y_prob=v['y_prob'][1:], label_mask=v['label_mask'][1:]),
            'unknown_record': lambda v: v['record_key'].__setitem__(0, 'Ningbo/fake_record'),
            'train_record': lambda v: v['record_key'].__setitem__(0, train_key),
            'flipped_label': lambda v: v['y_true'].__setitem__((0, 0), 1 - v['y_true'][0, 0]),
            'changed_mask': lambda v: v['label_mask'].__setitem__((0, 0), 0),
        }
        for name, mutate in cases.items():
            with self.subTest(case=name):
                target.write_bytes(original)
                self.rewrite(target, mutate)
                self.assert_rejected('strategy', self.files['std', 'test', 2], target)

    def test_parameter_validation_happens_before_loading(self):
        ref, cand = self.files['std', 'test', 2], self.files['struct', 'test', 2]
        bad = [dict(kind='invalid'), dict(seed=True), dict(seed=-1), dict(seed=None),
               dict(seed=1.5), dict(n_bootstrap=True), dict(n_bootstrap=0), dict(n_bootstrap=-5),
               dict(n_bootstrap=MIN_BOOTSTRAP - 1), dict(n_bootstrap=float(MIN_BOOTSTRAP)),
               dict(alpha=0), dict(alpha=1), dict(alpha=True), dict(alpha=float('nan')), dict(alpha=1.5)]
        for override in bad:
            with self.subTest(**{k: repr(v) for k, v in override.items()}):
                args = {**dict(kind='strategy', seed=7, n_bootstrap=N_BOOT), **override}
                with self.assertRaises(ValueError):
                    paired_bootstrap(ref, cand, **args)
                with self.assertRaises(ValueError):
                    paired_bootstrap(self.root / 'missing_a.npz', self.root / 'missing_b.npz', **args)


class OutputAndCliTests(BundleFixture):
    def test_output_contract_and_overwrite_refusal(self):
        ref, cand = self.files['std', 'test', 2], self.files['struct', 'test', 2]
        result = self.run_boot('strategy', ref, cand)
        rows = write_bootstrap(result, self.root / 'out')
        self.assertEqual(len(rows), 2 * (len(label_columns()) + 1))
        with (self.root / 'out/bootstrap.csv').open(newline='') as stream:
            reader = csv.DictReader(stream)
            saved = list(reader)
        self.assertEqual(tuple(reader.fieldnames), BOOTSTRAP_COLUMNS)
        self.assertEqual({r['diagnosis'] for r in saved}, {*label_columns(), 'macro'})
        self.assertTrue(all(r['resample_unit'] == 'group' and r['evaluation_split'] == 'test'
                            and r['n_records'] == '150' and r['n_resample_units'] == '150'
                            and r['ci_level'] == '0.95' for r in saved))
        meta = json.loads((self.root / 'out/bootstrap.json').read_text())
        self.assertEqual([i['sha256'] for i in meta['inputs']],
                         [hashlib.sha256(p.read_bytes()).hexdigest() for p in (ref, cand)])
        self.assertEqual([i['role'] for i in meta['inputs']], ['reference', 'candidate'])
        self.assertEqual(meta['interpretation'], INTERPRETATION)
        self.assertEqual(meta['resample_unit'], 'group')
        self.assertEqual(meta['label_names'], label_columns())
        expected_impl = {
            'src/evaluation/bootstrap.py',
            'src/evaluation/metrics.py',
            'src/evaluation/results.py',
        }
        self.assertEqual(set(meta['implementation_sha256']), expected_impl)
        for relative, digest in meta['implementation_sha256'].items():
            self.assertEqual(digest, hashlib.sha256(Path(relative).read_bytes()).hexdigest())
        expected_frozen = {
            'configs/rescnn.yaml',
            'configs/transformer.yaml',
            'configs/production_hparams.json',
        }
        self.assertEqual(set(meta['frozen_config_sha256']), expected_frozen)
        for relative, digest in meta['frozen_config_sha256'].items():
            self.assertEqual(digest, hashlib.sha256(Path(relative).read_bytes()).hexdigest())
        with self.assertRaises(FileExistsError):
            write_bootstrap(result, self.root / 'out')

    def test_cli_roundtrip_and_failures(self):
        ref, cand = self.files['std', 'test', 12], self.files['std', 'test', 2]
        base = [sys.executable, '-m', 'scripts.bootstrap_compare', 'lead', '--reference', str(ref),
                '--candidate', str(cand), '--n-bootstrap', str(N_BOOT)]
        ok = subprocess.run(base + ['--seed', '3', '--output-dir', str(self.root / 'cli')],
                            capture_output=True, text=True)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn('macro auroc', ok.stdout)
        self.assertTrue((self.root / 'cli/bootstrap.json').exists())
        no_seed = subprocess.run(base + ['--output-dir', str(self.root / 'cli_noseed')],
                                 capture_output=True, text=True)
        self.assertNotEqual(no_seed.returncode, 0)
        self.assertFalse((self.root / 'cli_noseed').exists())
        wrong = subprocess.run([sys.executable, '-m', 'scripts.bootstrap_compare', 'strategy',
                                '--reference', str(ref), '--candidate', str(cand), '--seed', '3',
                                '--output-dir', str(self.root / 'cli_wrong')], capture_output=True, text=True)
        self.assertEqual(wrong.returncode, 1)
        self.assertIn('error:', wrong.stderr)
        self.assertFalse((self.root / 'cli_wrong').exists())
        missing = subprocess.run([sys.executable, '-m', 'scripts.bootstrap_compare', 'lead',
                                  '--reference', str(self.root / 'missing.npz'), '--candidate', str(cand),
                                  '--seed', '3', '--output-dir', str(self.root / 'cli_missing')],
                                 capture_output=True, text=True)
        self.assertEqual(missing.returncode, 1)
        self.assertIn('error:', missing.stderr)
        self.assertFalse((self.root / 'cli_missing').exists())


class EngineTests(unittest.TestCase):
    def test_clusters_are_drawn_whole(self):
        groups = np.array(['g1', 'g2', 'g1', '', 'g3', 'g3', 'g3', '', 'g2', 'g4'])
        keys = np.array([f'D/r{i}' for i in range(len(groups))])
        order, starts, sizes = resample_units(keys, groups)
        self.assertEqual(sizes.tolist(), [2, 2, 1, 3, 1, 1])
        rng = np.random.Generator(np.random.PCG64(0))
        for _ in range(200):
            counts = np.bincount(draw_indices(rng, order, starts, sizes), minlength=len(keys))
            for group in ('g1', 'g2', 'g3'):
                self.assertEqual(len(set(counts[groups == group])), 1)

    def test_empty_group_ids_are_singletons_and_cannot_collide(self):
        order, starts, sizes = resample_units(['D/a', 'D/b', 'D/c'], ['', '', ''])
        self.assertEqual(sizes.tolist(), [1, 1, 1])
        _, _, sizes = resample_units(['D/x', 'D/y'], ['', 'D/x'])
        self.assertEqual(sizes.tolist(), [1, 1])
        with self.assertRaises(ValueError):
            resample_units(['D/a', 'D/b'], ['g'])

    def test_singleton_clusters_reduce_to_record_draws(self):
        n = 40
        order, starts, sizes = resample_units([f'D/r{i}' for i in range(n)], [f'D/r{i}' for i in range(n)])
        drawn = draw_indices(np.random.Generator(np.random.PCG64(5)), order, starts, sizes)
        direct = np.random.Generator(np.random.PCG64(5)).integers(0, n, size=n)
        np.testing.assert_array_equal(drawn, direct)

    def arrays(self, positives):
        rng = np.random.default_rng(0)
        n = 30
        y = np.zeros((n, 2))
        y[:positives, 0] = 1
        y[::2, 1] = 1
        return (y, np.ones_like(y, dtype=bool), rng.random(y.shape), rng.random(y.shape),
                [f'D/r{i}' for i in range(n)], [''] * n)

    def test_degenerate_replicates_fail_loudly_unless_allowed(self):
        args = self.arrays(positives=1)
        options = dict(seed=1, n_bootstrap=N_BOOT, alpha=.05, label_names=['rare', 'common'])
        with self.assertRaisesRegex(ValueError, 'undefined for rare/auroc'):
            bootstrap_arrays(*args, **options)
        stats = {(s['diagnosis'], s['metric']): s
                 for s in bootstrap_arrays(*args, allow_degenerate=True, **options)['stats']}
        self.assertLess(stats['rare', 'auroc']['n_valid_replicates'], N_BOOT)
        self.assertEqual(stats['macro', 'auroc']['n_valid_replicates'],
                         stats['rare', 'auroc']['n_valid_replicates'])
        self.assertEqual(stats['common', 'auroc']['n_valid_replicates'], N_BOOT)

    def test_metric_undefined_on_full_set_rejected(self):
        with self.assertRaisesRegex(ValueError, 'undefined on the full held-out set'):
            bootstrap_arrays(*self.arrays(positives=0), seed=1, n_bootstrap=N_BOOT, alpha=.05,
                             allow_degenerate=True, label_names=['rare', 'common'])


if __name__ == '__main__':
    unittest.main()
