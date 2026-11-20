"""C-to-D integration using synthetic waveforms and frozen development IDs.

Requires the real neural runtime and Person C's merged embedding interface.
The manifest keys establish split membership only; these waveforms are generated
fixtures and make no claim about real ECG or trained-checkpoint behavior.
"""
from copy import deepcopy
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.analysis.source_probe import bundle_from_result, make_provenance
from src.data.splits import load_rotation


PROJECT_ROOT = Path(__file__).resolve().parents[1]


if importlib.util.find_spec('torch') is None:
    DEPENDENCY_SKIP = 'requires torch for the actual C embedding integration'
elif importlib.util.find_spec('src.models.embeddings') is None:
    DEPENDENCY_SKIP = "requires Person C's merged src.models.embeddings interface"
else:
    DEPENDENCY_SKIP = None
    import torch

    from src.masking.lead_masks import LEAD_CONFIGS, apply_lead_mask
    from src.models.embeddings import extract_embeddings
    from src.models.residual_cnn import ResidualCNN
    from src.models.waveform_transformer import WaveformTransformer
    from src.training.checkpointing import load_checkpoint, save_checkpoint


@unittest.skipIf(DEPENDENCY_SKIP is not None, DEPENDENCY_SKIP or '')
class SourceProbeEmbeddingIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rotation = load_rotation('Ningbo', smoke=True)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def checkpoint_fixture(self, architecture):
        if architecture == 'residual_cnn':
            model_type = ResidualCNN
            model_config = dict(num_classes=4, stem_channels=4, channels=[8, 16])
        else:
            model_type = WaveformTransformer
            model_config = dict(num_classes=4, patch_size=8, d_model=16,
                                num_layers=1, num_heads=2, ff_dim=32, max_length=64)
        config = dict(architecture=architecture, training_strategy='standard',
                      holdout_dataset='Ningbo', seed=42, smoke=True,
                      model=model_config,
                      runtime={
                          'manifest_sha256': hashlib.sha256(
                              (PROJECT_ROOT / 'manifests/splits/smoke_heldout_Ningbo.csv.gz')
                              .read_bytes()).hexdigest(),
                          'label_map_sha256': hashlib.sha256(
                              (PROJECT_ROOT / 'manifests/labels/label_map.json')
                              .read_bytes()).hexdigest(),
                      })
        config_path = self.root / 'config.json'
        config_path.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
        checkpoint_path = self.root / 'checkpoint.pt'
        # Preserve the suite's RNG while creating a real, shape-matched checkpoint.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            original = model_type(**model_config)
            save_checkpoint(checkpoint_path, model=original, epoch=0,
                            best_metric=None, config=config,
                            metadata={'synthetic_fixture': True}, include_rng_state=False)
            model = model_type(**model_config)
        loaded = load_checkpoint(checkpoint_path, model=model, map_location='cpu', strict=True)
        self.assertEqual(loaded['config'], config)
        for key, expected in original.state_dict().items():
            torch.testing.assert_close(model.state_dict()[key], expected, rtol=0, atol=0)
        model.eval().requires_grad_(False)
        provenance = make_provenance(checkpoint_path, config_path, source_commit='a' * 40)
        return model, provenance

    def batch_fixture(self, split):
        rows = self.rotation[self.rotation['split'] == split].iloc[:2]
        self.assertEqual(len(rows), 2)
        self.assertFalse((rows['dataset'] == 'Ningbo').any())
        waveform = torch.randn(2, 12, 64, generator=torch.Generator().manual_seed(27))
        return dict(
            waveform=waveform,
            time_mask=torch.arange(64)[None, :] < torch.tensor([[47], [64]]),
            record_key=list(rows['record_key']),
            labels=torch.zeros(2, 4),
            source_labels=list(rows['dataset']),
            metadata=[dict(dataset_id=row.dataset, raw_diagnosis='synthetic')
                      for row in rows.itertuples()],
        )

    def assert_backbone_integration(self, architecture):
        model, provenance = self.checkpoint_fixture(architecture)
        before_state = {key: value.clone() for key, value in model.state_dict().items()}
        before_modes = [module.training for module in model.modules()]
        before_requires_grad = [parameter.requires_grad for parameter in model.parameters()]
        for lead_count in (12, 6, 4, 3, 2):
            for split in ('train', 'val'):
                with self.subTest(architecture=architecture, lead_count=lead_count, split=split):
                    batch = self.batch_fixture(split)
                    before_batch = deepcopy(batch)
                    result = extract_embeddings(model, [batch], lead_count=lead_count)
                    self.assertEqual(result.record_keys, tuple(batch['record_key']))
                    self.assertEqual(result.embeddings.shape, (2, 16))
                    self.assertEqual(result.lead_names, tuple(LEAD_CONFIGS[lead_count]))
                    self.assertEqual(result.embeddings.device.type, 'cpu')
                    self.assertFalse(result.embeddings.requires_grad)
                    self.assertFalse(result.embeddings.is_inference())
                    with torch.no_grad():
                        expected = model.forward_features(
                            apply_lead_mask(batch['waveform'], lead_count), batch['time_mask'])
                    torch.testing.assert_close(result.embeddings, expected, rtol=0, atol=0)

                    changed = dict(batch, labels=torch.ones(2, 4),
                                   source_labels=['changed source', 'another source'],
                                   metadata=[{'raw_diagnosis': 'changed', 'dataset_id': 'changed'}] * 2)
                    ignored = extract_embeddings(model, [changed], lead_count=lead_count)
                    torch.testing.assert_close(result.embeddings, ignored.embeddings, rtol=0, atol=0)

                    bundle = bundle_from_result(result, split=split, provenance=provenance)
                    self.assertEqual(bundle.record_keys, result.record_keys)
                    self.assertEqual(bundle.embeddings.shape, (2, 16))
                    self.assertEqual(bundle.metadata['split'], split)
                    self.assertEqual(bundle.metadata['lead_count'], lead_count)
                    self.assertEqual(bundle.metadata['lead_names'], list(LEAD_CONFIGS[lead_count]))
                    self.assertEqual(bundle.metadata['representation'], result.representation)
                    np.testing.assert_array_equal(bundle.embeddings, result.embeddings.numpy())
                    self.assertFalse(np.shares_memory(bundle.embeddings, result.embeddings.numpy()))
                    before_features = result.embeddings.clone()
                    bundle.embeddings[0, 0] += 100
                    torch.testing.assert_close(result.embeddings, before_features, rtol=0, atol=0)

                    bad_names = replace(result, lead_names=tuple(reversed(result.lead_names)))
                    with self.assertRaisesRegex(ValueError, 'official shared lead condition'):
                        bundle_from_result(bad_names, split=split, provenance=provenance)
                    torch.testing.assert_close(batch['waveform'], before_batch['waveform'], rtol=0, atol=0)
                    torch.testing.assert_close(batch['time_mask'], before_batch['time_mask'], rtol=0, atol=0)
                    torch.testing.assert_close(batch['labels'], before_batch['labels'], rtol=0, atol=0)
                    self.assertEqual(batch['metadata'], before_batch['metadata'])
                    self.assertEqual(batch['source_labels'], before_batch['source_labels'])
                    self.assertEqual(batch['record_key'], before_batch['record_key'])
        for key, expected in before_state.items():
            torch.testing.assert_close(model.state_dict()[key], expected, rtol=0, atol=0)
        self.assertEqual([module.training for module in model.modules()], before_modes)
        self.assertEqual([parameter.requires_grad for parameter in model.parameters()], before_requires_grad)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_residual_cnn_all_official_lead_conditions(self):
        self.assert_backbone_integration('residual_cnn')

    def test_transformer_all_official_lead_conditions(self):
        self.assert_backbone_integration('waveform_transformer')


if __name__ == '__main__':
    unittest.main()
