"""Source-probe protocol checks using synthetic embeddings and frozen B IDs.

These tests make no claim about the source information in trained ECG models.
They require no waveform data, checkpoint deserialization, or neural runtime.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.analysis.source_probe import (
    EmbeddingBundle, fit_source_probe, load_bundle, make_provenance,
    run_source_probe, save_bundle,
)
from src.data.labels import DATASETS
from src.data.splits import load_rotation


LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']


class SourceProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rotation = load_rotation('Ningbo', smoke=True)
        cls.sources = [source for source in DATASETS if source != 'Ningbo']

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.checkpoint = self.root / 'checkpoint.pt'
        # Provenance hashes the checkpoint without loading its contents.
        self.checkpoint.write_bytes(b'synthetic checkpoint identity, not a torch archive')
        repo = Path(__file__).resolve().parents[1]
        runtime_hashes = {
            'manifest_sha256': hashlib.sha256(
                (repo / 'manifests/splits/smoke_heldout_Ningbo.csv.gz').read_bytes()).hexdigest(),
            'label_map_sha256': hashlib.sha256(
                (repo / 'manifests/labels/label_map.json').read_bytes()).hexdigest(),
        }
        self.config = {
            'architecture': 'residual_cnn',
            'training_strategy': 'standard',
            'holdout_dataset': 'Ningbo',
            'seed': 42,
            'smoke': True,
            'model': {'channels': [4]},
            'runtime': runtime_hashes,
        }
        self.config_path = self.root / 'config.json'
        self.config_path.write_text(json.dumps(self.config, indent=2) + '\n')
        self.provenance = make_provenance(
            self.checkpoint, self.config_path, source_commit='a' * 40)
        self.train = self.bundle('train', seed=7)
        self.val = self.bundle('val', seed=8)

    def bundle(self, split, *, seed):
        rows = self.rotation[self.rotation['split'] == split]
        y = np.array([self.sources.index(source) for source in rows['dataset']], dtype=int)
        rng = np.random.default_rng(seed)
        x = rng.normal(scale=.03, size=(len(rows), 4))
        x[:, :3] += np.eye(3)[y] * 10
        return EmbeddingBundle(
            embeddings=x.astype(np.float32),
            record_keys=tuple(rows['record_key']),
            metadata=dict(deepcopy(self.provenance), split=split, lead_count=12,
                          lead_names=list(LEADS), representation='pooled_pre_dropout_v1'))

    @staticmethod
    def changed(bundle, *, embeddings=None, record_keys=None, metadata=None):
        return EmbeddingBundle(
            embeddings=bundle.embeddings.copy() if embeddings is None else embeddings,
            record_keys=bundle.record_keys if record_keys is None else tuple(record_keys),
            metadata=deepcopy(bundle.metadata) if metadata is None else metadata)

    def assert_rejected(self, *, train=None, val=None, rotation=None, seed=42):
        with self.assertRaises(ValueError):
            fit_source_probe(self.train if train is None else train,
                             self.val if val is None else val,
                             self.rotation if rotation is None else rotation,
                             seed=seed)

    def test_separable_sources_have_correct_metrics_probabilities_and_class_order(self):
        result = fit_source_probe(self.train, self.val, self.rotation)
        self.assertEqual(result.record_keys, tuple(sorted(self.val.record_keys)))
        source_by_key = dict(zip(self.rotation['record_key'], self.rotation['dataset']))
        expected_y = np.array([self.sources.index(source_by_key[key]) for key in result.record_keys])
        np.testing.assert_array_equal(result.y_true, expected_y)
        np.testing.assert_array_equal(result.y_pred, expected_y)
        self.assertTrue(np.issubdtype(result.y_true.dtype, np.integer))
        self.assertEqual(result.y_prob.shape, (150, 3))
        self.assertTrue(np.isfinite(result.y_prob).all())
        self.assertTrue(((result.y_prob >= 0) & (result.y_prob <= 1)).all())
        np.testing.assert_allclose(result.y_prob.sum(axis=1), 1., atol=1e-12)
        self.assertEqual(result.report['source_classes'], self.sources)
        for name in ('accuracy', 'balanced_accuracy', 'macro_f1'):
            self.assertAlmostEqual(result.report['metrics'][name], 1.)
        self.assertAlmostEqual(result.report['uniform_chance']['expected_accuracy'], 1 / 3)

    def test_source_counts_and_majority_baseline_use_frozen_training_memberships(self):
        result = fit_source_probe(self.train, self.val, self.rotation)
        self.assertEqual(result.report['train_source_counts'],
                         {'PTB-XL': 361, 'Georgia': 170, 'Chapman-Shaoxing': 169})
        self.assertEqual(result.report['eval_source_counts'],
                         {'PTB-XL': 77, 'Georgia': 36, 'Chapman-Shaoxing': 37})
        baseline = result.report['majority_baseline']
        self.assertEqual(baseline['source'], 'PTB-XL')
        self.assertAlmostEqual(baseline['accuracy'], 77 / 150)
        self.assertAlmostEqual(baseline['balanced_accuracy'], 1 / 3)
        self.assertAlmostEqual(baseline['macro_f1'], (2 * 77 / (150 + 77)) / 3)

    def test_constant_embeddings_report_imbalance_without_spurious_perfect_accuracy(self):
        train = self.changed(self.train, embeddings=np.ones_like(self.train.embeddings))
        val = self.changed(self.val, embeddings=np.ones_like(self.val.embeddings))
        result = fit_source_probe(train, val, self.rotation)
        self.assertAlmostEqual(result.report['metrics']['accuracy'], 77 / 150)
        self.assertAlmostEqual(result.report['metrics']['balanced_accuracy'], 1 / 3)
        self.assertAlmostEqual(result.report['metrics']['macro_f1'], (2 * 77 / 227) / 3)
        self.assertTrue(np.isfinite(result.y_prob).all())
        np.testing.assert_allclose(result.report['scaler']['scale'], np.ones(4))

    def test_independent_embedding_and_rotation_permutations_preserve_results(self):
        expected = fit_source_probe(self.train, self.val, self.rotation)
        rng = np.random.default_rng(91)
        bundles = []
        for bundle in (self.train, self.val):
            order = rng.permutation(len(bundle.record_keys))
            bundles.append(self.changed(bundle, embeddings=bundle.embeddings[order],
                                        record_keys=[bundle.record_keys[i] for i in order]))
        rotation = self.rotation.sample(frac=1, random_state=13).reset_index(drop=True)
        actual = fit_source_probe(*bundles, rotation)
        self.assertEqual(actual.record_keys, expected.record_keys)
        np.testing.assert_array_equal(actual.y_true, expected.y_true)
        np.testing.assert_array_equal(actual.y_pred, expected.y_pred)
        np.testing.assert_allclose(actual.y_prob, expected.y_prob, rtol=0, atol=1e-12)

    def test_scaler_statistics_are_fitted_on_training_embeddings_only(self):
        shifted = self.val.embeddings.astype(np.float64).copy()
        shifted[:, 3] += 1e6
        result = fit_source_probe(self.train, self.changed(self.val, embeddings=shifted), self.rotation)
        train = self.train.embeddings.astype(np.float64)
        np.testing.assert_allclose(result.report['scaler']['mean'], train.mean(axis=0), atol=1e-12)
        np.testing.assert_allclose(result.report['scaler']['var'], train.var(axis=0), atol=1e-12)
        np.testing.assert_allclose(result.report['scaler']['scale'], train.std(axis=0), atol=1e-12)
        self.assertLess(abs(result.report['scaler']['mean'][3]), 1.)

    def test_report_records_fixed_probe_parameters_and_fitted_model(self):
        result = fit_source_probe(self.train, self.val, self.rotation, seed=19)
        model = result.report['model']
        for name, expected in {'C': 1., 'solver': 'lbfgs', 'max_iter': 1000,
                               'tol': 1e-4, 'random_state': 19}.items():
            self.assertEqual(model['parameters'][name], expected)
        self.assertEqual(np.asarray(model['coef']).shape, (3, 4))
        self.assertEqual(np.asarray(model['intercept']).shape, (3,))
        self.assertTrue(np.isfinite(model['coef']).all())
        self.assertTrue((np.asarray(model['n_iter']) > 0).all())
        self.assertIn('protocol', result.report)
        # The report must identify the training exposure of the frozen encoder.
        self.assertIn('exposure', json.dumps(result.report).lower())

    def test_missing_unknown_duplicate_and_extra_training_keys_are_rejected(self):
        cases = [
            self.changed(self.train, embeddings=self.train.embeddings[:-1],
                         record_keys=self.train.record_keys[:-1]),
            self.changed(self.train, record_keys=('PTB-XL/not-a-frozen-record',) + self.train.record_keys[1:]),
            self.changed(self.train, record_keys=(self.train.record_keys[1],) + self.train.record_keys[1:]),
            self.changed(self.train, embeddings=np.vstack([self.train.embeddings, self.train.embeddings[:1]]),
                         record_keys=self.train.record_keys + ('PTB-XL/extra',)),
        ]
        for index, train in enumerate(cases):
            with self.subTest(case=index):
                self.assert_rejected(train=train)

    def test_validation_requires_exact_membership_and_unique_ids(self):
        cases = [
            self.changed(self.val, embeddings=self.val.embeddings[:-1], record_keys=self.val.record_keys[:-1]),
            self.changed(self.val, record_keys=(self.train.record_keys[0],) + self.val.record_keys[1:]),
            self.changed(self.val, record_keys=(self.val.record_keys[1],) + self.val.record_keys[1:]),
        ]
        for index, val in enumerate(cases):
            with self.subTest(case=index):
                self.assert_rejected(val=val)

    def test_heldout_outer_test_keys_cannot_enter_either_probe_split(self):
        heldout_key = self.rotation.loc[self.rotation['split'] == 'test', 'record_key'].iloc[0]
        for split, bundle in (('train', self.train), ('val', self.val)):
            with self.subTest(split=split):
                invalid = self.changed(bundle, record_keys=(heldout_key,) + bundle.record_keys[1:])
                self.assert_rejected(**{split: invalid})

    def test_wrong_split_roles_and_outer_test_metadata_are_rejected(self):
        for split, bundle, wrong in [('train', self.train, 'val'), ('val', self.val, 'train'),
                                     ('train', self.train, 'test'), ('val', self.val, 'test')]:
            with self.subTest(split=split, wrong=wrong):
                metadata = dict(deepcopy(bundle.metadata), split=wrong)
                self.assert_rejected(**{split: self.changed(bundle, metadata=metadata)})

    def test_checkpoint_and_config_provenance_must_match_across_splits(self):
        other_checkpoint = self.root / 'other.pt'
        other_checkpoint.write_bytes(b'another synthetic checkpoint')
        other_config = self.root / 'other.json'
        other_config.write_text(json.dumps(dict(self.config, seed=43)))
        provenances = [
            make_provenance(other_checkpoint, self.config_path, source_commit='a' * 40),
            make_provenance(self.checkpoint, other_config, source_commit='a' * 40),
        ]
        for provenance in provenances:
            metadata = dict(provenance, split='val', lead_count=12,
                            lead_names=list(LEADS), representation='pooled_pre_dropout_v1')
            with self.subTest(metadata=provenance):
                self.assert_rejected(val=self.changed(self.val, metadata=metadata))

    def test_incomplete_leads_wrong_order_and_wrong_representation_are_rejected(self):
        bad_fields = [dict(lead_count=6), dict(lead_names=list(reversed(LEADS))),
                      dict(lead_names=LEADS[:-1]), dict(representation='logits')]
        for fields in bad_fields:
            with self.subTest(fields=fields):
                # Identically wrong metadata in both archives must still fail.
                train = self.changed(self.train, metadata=dict(deepcopy(self.train.metadata), **fields))
                val = self.changed(self.val, metadata=dict(deepcopy(self.val.metadata), **fields))
                self.assert_rejected(train=train, val=val)

    def test_missing_required_metadata_is_rejected(self):
        for name in ('split', 'lead_count', 'lead_names', 'representation'):
            metadata = deepcopy(self.val.metadata)
            del metadata[name]
            with self.subTest(field=name):
                self.assert_rejected(val=self.changed(self.val, metadata=metadata))

    def test_nonfinite_and_bad_embedding_shapes_are_rejected(self):
        cases = [np.zeros((len(self.val.record_keys), 5)),
                 np.zeros(len(self.val.record_keys)), self.val.embeddings[:-1]]
        for bad in (np.nan, np.inf, -np.inf):
            x = self.val.embeddings.copy()
            x[0, 0] = bad
            cases.append(x)
        for index, embeddings in enumerate(cases):
            with self.subTest(case=index):
                self.assert_rejected(val=self.changed(self.val, embeddings=embeddings))
        self.assert_rejected(train=self.changed(self.train, embeddings=self.train.embeddings[:, :3]),
                             val=self.changed(self.val, embeddings=self.val.embeddings[:, :3]))

    def test_cross_split_group_patient_and_signal_hash_leakage_are_rejected(self):
        dataset = self.sources[0]
        train_index = self.rotation.index[(self.rotation['dataset'] == dataset) &
                                         (self.rotation['split'] == 'train')][0]
        val_index = self.rotation.index[(self.rotation['dataset'] == dataset) &
                                       (self.rotation['split'] == 'val')][0]
        for column in ('group_id', 'patient_id', 'physical_sha256'):
            rotation = self.rotation.copy(deep=True)
            self.assertTrue(rotation.loc[val_index, column])
            rotation.loc[train_index, column] = rotation.loc[val_index, column]
            with self.subTest(column=column):
                self.assert_rejected(rotation=rotation)

    def test_invalid_probe_seeds_are_rejected(self):
        for seed in (True, -1, 2 ** 32, 3.5, '42', None):
            with self.subTest(seed=seed):
                self.assert_rejected(seed=seed)

    def test_provenance_preserves_exact_config_and_hashes_actual_files(self):
        self.assertEqual(self.provenance['config_text'], self.config_path.read_text())
        self.assertEqual(self.provenance['config_sha256'],
                         hashlib.sha256(self.config_path.read_bytes()).hexdigest())
        self.assertEqual(self.provenance['checkpoint_sha256'],
                         hashlib.sha256(self.checkpoint.read_bytes()).hexdigest())
        self.assertEqual(self.provenance['source_commit'], 'a' * 40)
        self.assertEqual(self.provenance['architecture'], 'residual_cnn')
        self.assertEqual(self.provenance['feature_dim'], 4)
        self.assertEqual(self.provenance['held_out_dataset'], 'Ningbo')
        self.assertEqual(self.provenance['backbone_seed'], 42)

    def test_transformer_and_structured_dropout_provenance_is_supported(self):
        config = dict(self.config, architecture='waveform_transformer',
                      training_strategy='structured_lead_dropout', model={'d_model': 4})
        self.config_path.write_text(json.dumps(config))
        provenance = make_provenance(self.checkpoint, self.config_path, source_commit='b' * 40)
        self.assertEqual(provenance['architecture'], 'waveform_transformer')
        self.assertEqual(provenance['training_strategy'], 'structured_lead_dropout')
        self.assertEqual(provenance['feature_dim'], 4)

    def test_matching_original_training_runtime_hashes_are_preserved(self):
        stored_config = json.loads(self.provenance['config_text'])
        self.assertEqual(stored_config['runtime'], self.config['runtime'])
        for name, digest in self.config['runtime'].items():
            self.assertEqual(self.provenance[name], digest)
        path = self.root / 'matching-runtime.npz'
        save_bundle(path, self.train)
        loaded = load_bundle(path)
        self.assertEqual(json.loads(loaded.metadata['config_text'])['runtime'], self.config['runtime'])

    def test_mismatched_original_training_runtime_hashes_are_rejected(self):
        for field in ('manifest_sha256', 'label_map_sha256'):
            config = deepcopy(self.config)
            config['runtime'][field] = '0' * 64
            self.config_path.write_text(json.dumps(config))
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    make_provenance(self.checkpoint, self.config_path, source_commit='a' * 40)

    def test_original_training_runtime_and_both_hashes_are_required(self):
        configs = []
        no_runtime = deepcopy(self.config)
        del no_runtime['runtime']
        configs.append(no_runtime)
        for field in ('manifest_sha256', 'label_map_sha256'):
            config = deepcopy(self.config)
            del config['runtime'][field]
            configs.append(config)
        for index, config in enumerate(configs):
            self.config_path.write_text(json.dumps(config))
            with self.subTest(case=index):
                with self.assertRaises(ValueError):
                    make_provenance(self.checkpoint, self.config_path, source_commit='a' * 40)

    def test_loader_and_fit_reject_stale_original_runtime_despite_valid_config_hash(self):
        for field in ('manifest_sha256', 'label_map_sha256'):
            config = deepcopy(self.config)
            config['runtime'][field] = '0' * 64
            text = json.dumps(config)
            config_hash = hashlib.sha256(text.encode()).hexdigest()
            train_meta = dict(deepcopy(self.train.metadata), config_text=text, config_sha256=config_hash)
            val_meta = dict(deepcopy(self.val.metadata), config_text=text, config_sha256=config_hash)
            with self.subTest(field=field):
                self.assert_rejected(train=self.changed(self.train, metadata=train_meta),
                                     val=self.changed(self.val, metadata=val_meta))
                path = self.root / f'stale-runtime-{field}.npz'
                np.savez_compressed(path, embeddings=self.train.embeddings,
                                    record_keys=np.asarray(self.train.record_keys, dtype=str),
                                    metadata=json.dumps(train_meta))
                with self.assertRaises(ValueError):
                    load_bundle(path)

    def test_invalid_backbone_config_is_rejected_before_bundle_creation(self):
        changes = [dict(architecture='unknown'), dict(training_strategy='baseline'),
                   dict(holdout_dataset='unknown'), dict(seed=True), dict(seed='42'),
                   dict(smoke='true'), dict(model={'channels': []}),
                   dict(model={'channels': [0]})]
        for fields in changes:
            self.config_path.write_text(json.dumps(dict(self.config, **fields)))
            with self.subTest(fields=fields):
                with self.assertRaises(ValueError):
                    make_provenance(self.checkpoint, self.config_path, source_commit='a' * 40)

    def test_stale_frozen_artifact_hashes_are_rejected_even_when_bundles_agree(self):
        for field in ('manifest_sha256', 'split_meta_sha256', 'label_map_sha256',
                      'preprocessing_config_sha256', 'lead_mask_code_sha256'):
            train_meta = dict(deepcopy(self.train.metadata), **{field: '0' * 64})
            val_meta = dict(deepcopy(self.val.metadata), **{field: '0' * 64})
            with self.subTest(field=field):
                self.assert_rejected(train=self.changed(self.train, metadata=train_meta),
                                     val=self.changed(self.val, metadata=val_meta))

    def test_config_hash_and_metadata_must_agree_with_stored_config_text(self):
        for rehash in (False, True):
            metadata = deepcopy(self.val.metadata)
            metadata['config_text'] = json.dumps(dict(self.config, seed=43))
            if rehash:
                metadata['config_sha256'] = hashlib.sha256(metadata['config_text'].encode()).hexdigest()
            with self.subTest(rehash=rehash):
                self.assert_rejected(val=self.changed(self.val, metadata=metadata))

    def test_bundle_roundtrip_uses_pickle_free_numeric_and_unicode_arrays(self):
        path = self.root / 'train.npz'
        save_bundle(path, self.train)
        with np.load(path, allow_pickle=False) as archive:
            self.assertTrue(archive.files)
            for name in archive.files:
                self.assertIn(archive[name].dtype.kind, 'biufU', name)
        actual = load_bundle(path)
        np.testing.assert_array_equal(actual.embeddings, self.train.embeddings)
        self.assertEqual(actual.record_keys, self.train.record_keys)
        self.assertEqual(actual.metadata, self.train.metadata)

    def test_bundle_save_refuses_overwrite_without_changing_original(self):
        path = self.root / 'train.npz'
        save_bundle(path, self.train)
        before = path.read_bytes()
        with self.assertRaises(FileExistsError):
            save_bundle(path, self.val)
        self.assertEqual(path.read_bytes(), before)

    def test_object_embedding_archives_are_rejected(self):
        bad = self.changed(self.train, embeddings=self.train.embeddings.astype(object))
        with self.assertRaises(ValueError):
            save_bundle(self.root / 'object.npz', bad)

    def test_loader_refuses_pickled_object_arrays(self):
        path = self.root / 'untrusted.npz'
        np.savez_compressed(path, embeddings=self.train.embeddings.astype(object),
                            record_keys=np.asarray(self.train.record_keys, dtype=str),
                            metadata=json.dumps(self.train.metadata))
        with self.assertRaises(ValueError):
            load_bundle(path)

    def test_loader_revalidates_archive_ids_values_and_frozen_provenance(self):
        path = self.root / 'tampered.npz'
        for kind in ('duplicate_ids', 'nonfinite', 'stale_artifact'):
            keys = np.asarray(self.train.record_keys, dtype=str)
            embeddings = self.train.embeddings.copy()
            metadata = deepcopy(self.train.metadata)
            if kind == 'duplicate_ids':
                keys[0] = keys[1]
            elif kind == 'nonfinite':
                embeddings[0, 0] = np.nan
            else:
                metadata['manifest_sha256'] = '0' * 64
            np.savez_compressed(path, embeddings=embeddings, record_keys=keys,
                                metadata=json.dumps(metadata))
            with self.subTest(kind=kind):
                with self.assertRaises(ValueError):
                    load_bundle(path)

    def test_end_to_end_emits_report_and_pickle_free_predictions_and_refuses_overwrite(self):
        train_path, val_path = self.root / 'train.npz', self.root / 'val.npz'
        save_bundle(train_path, self.train)
        save_bundle(val_path, self.val)
        output = self.root / 'probe'
        run_source_probe(train_path, val_path, output, seed=42)
        report_path = output / 'report.json'
        prediction_path = output / 'evaluation_predictions.npz'
        report = json.loads(report_path.read_text())
        self.assertEqual(report['source_classes'], self.sources)
        self.assertAlmostEqual(report['metrics']['accuracy'], 1.)
        with np.load(prediction_path, allow_pickle=False) as predictions:
            for name in predictions.files:
                self.assertIn(predictions[name].dtype.kind, 'biufU', name)
            self.assertEqual(predictions['y_prob'].shape, (150, 3))
            np.testing.assert_array_equal(predictions['y_true'], predictions['y_pred'])
        before = {path.name: path.read_bytes() for path in output.iterdir() if path.is_file()}
        with self.assertRaises(FileExistsError):
            run_source_probe(train_path, val_path, output, seed=42)
        self.assertEqual({path.name: path.read_bytes() for path in output.iterdir() if path.is_file()}, before)


if __name__ == '__main__':
    unittest.main()
