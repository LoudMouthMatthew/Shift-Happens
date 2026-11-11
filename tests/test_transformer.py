"""Person D interface, optimizer, masking compatibility and checkpoint tests.

Mirrors tests/test_residual_cnn.py so both deep models pass the same checks.
"""
import io
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import yaml

from src.models.waveform_transformer import WaveformTransformer, count_trainable_parameters


@pytest.fixture(autouse=True)
def reproducible_cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize('batch,length,classes', [(1, 1, 1), (3, 65, 4),
                                                  (1, 5000, 7), (2, 4999, 3)])
def test_forward_backward_and_update(batch, length, classes):
    model = WaveformTransformer(classes)
    x = torch.randn(batch, 12, length)
    y = torch.randint(0, 2, (batch, classes)).float()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    before = model.patch_embedding.weight.detach().clone()
    logits = model(x)
    assert logits.shape == y.shape
    assert torch.isfinite(logits).all()
    loss = nn.BCEWithLogitsLoss()(logits, y)
    assert torch.isfinite(loss)
    loss.backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    optimizer.step()
    assert not torch.equal(before, model.patch_embedding.weight)


def test_no_convolution_layers():
    model = WaveformTransformer(4)
    for module in model.modules():
        assert not isinstance(module, (nn.Conv1d, nn.Conv2d))


def test_raw_logits_not_sigmoid():
    model = WaveformTransformer(2).eval()
    with torch.no_grad():
        model.classifier.weight.zero_()
        model.classifier.bias.copy_(torch.tensor([-2., 3.]))
        actual = model(torch.zeros(1, 12, 64))
    torch.testing.assert_close(actual, torch.tensor([[-2., 3.]]))


def test_zero_channels_and_all_zero_input_are_finite():
    # Compatibility only: E's official mask function owns lead selection.
    model = WaveformTransformer(3)
    for remaining in (12, 6, 4, 3, 2, 0):
        x = torch.randn(1, 12, 65)
        x[:, remaining:] = 0
        logits = model(x)
        assert logits.shape == (1, 3)
        assert torch.isfinite(logits).all()


def test_eval_repeatability_and_checkpoint_roundtrip():
    model = WaveformTransformer(4).eval()
    x = torch.randn(2, 12, 129)
    with torch.no_grad():
        expected = model(x)
        torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    restored = WaveformTransformer(4).eval()
    restored.load_state_dict(torch.load(buffer, weights_only=True))
    with torch.no_grad():
        torch.testing.assert_close(restored(x), expected, rtol=0, atol=0)


def test_parameter_count_and_config():
    config = yaml.safe_load((Path(__file__).resolve().parents[1] /
                             'configs/transformer.yaml').read_text())
    assert config['architecture'] == 'waveform_transformer'
    assert config['model']['num_classes'] is None
    model = WaveformTransformer(**{**config['model'], 'num_classes': 4})
    # Independent shape-based parameter budget: patch embedding, positions,
    # encoder layers, final LayerNorm and linear.
    d, ff, patch, layers, tokens = 128, 256, 50, 4, 100
    expected = 12 * patch * d + d
    expected += tokens * d
    per_layer = 3 * d * d + 3 * d + d * d + d
    per_layer += d * ff + ff + ff * d + d
    per_layer += 2 * 2 * d
    expected += layers * per_layer
    expected += 2 * d
    expected += d * 4 + 4
    assert count_trainable_parameters(model) == expected == 620420
    small = WaveformTransformer(2, patch_size=8, d_model=16, num_layers=1,
                                num_heads=2, ff_dim=32, max_length=32)
    assert small(torch.randn(1, 12, 32)).shape == (1, 2)


@pytest.mark.parametrize('shape', [(12, 64), (1, 6, 64), (0, 12, 64),
                                   (1, 12, 0), (1, 12, 5001), (1, 12, 64, 1)])
def test_invalid_shape(shape):
    with pytest.raises(ValueError):
        WaveformTransformer(4)(torch.zeros(shape))


def test_integer_input_rejected():
    with pytest.raises(TypeError):
        WaveformTransformer(4)(torch.zeros(1, 12, 64, dtype=torch.int64))


@pytest.mark.parametrize('kwargs', [dict(num_classes=None), dict(num_classes=0),
    dict(num_classes=True), dict(patch_size=0), dict(d_model=100, num_heads=8),
    dict(num_layers=0), dict(ff_dim=-1), dict(max_length=0), dict(dropout=1),
    dict(dropout=float('nan'))])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        WaveformTransformer(**{'num_classes': 4, **kwargs})


def test_provided_batch_acceptance_path(tmp_path, monkeypatch, capsys):
    from scripts.check_transformer import main
    path = tmp_path / 'synthetic_fixture.pt'
    torch.save({'waveform': torch.randn(1, 12, 65),
                'time_mask': torch.ones(1, 65, dtype=torch.bool),
                'labels': torch.tensor([[0., 1., 0.]])}, path)
    monkeypatch.setattr('sys.argv', ['check_transformer', '--num-classes', '3',
                                   '--batch', str(path)])
    main()
    assert '"forward_backward_update": "passed"' in capsys.readouterr().out


@pytest.mark.parametrize('invalid', ['nan_waveform', 'nan_label', 'nonbinary', 'wrong_k'])
def test_acceptance_rejects_bad_batch(tmp_path, monkeypatch, invalid):
    from scripts.check_transformer import main
    x, y = torch.randn(1, 12, 65), torch.zeros(1, 3)
    if invalid == 'nan_waveform':
        x[0, 0, 0] = float('nan')
    elif invalid == 'nan_label':
        y[0, 0] = float('nan')
    elif invalid == 'nonbinary':
        y[0, 0] = 2
    else:
        y = torch.zeros(1, 2)
    path = tmp_path / 'bad.pt'
    torch.save({'waveform': x, 'labels': y, 'time_mask': torch.ones(1, 65, dtype=torch.bool)}, path)
    monkeypatch.setattr('sys.argv', ['check_transformer', '--num-classes', '3',
                                   '--batch', str(path)])
    with pytest.raises(ValueError):
        main()


@pytest.mark.parametrize('length,valid', [(64, 1), (65, 33), (5000, 2500), (4999, 2501)])
def test_time_mask_forward_backward(length, valid):
    model = WaveformTransformer(4)
    x = torch.randn(1, 12, length, requires_grad=True)
    mask = torch.arange(length)[None, :] < valid
    output = model(x, time_mask=mask)
    assert output.shape == (1, 4) and torch.isfinite(output).all()
    output.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert not x.grad[:, :, valid:].any()
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


def test_full_mask_matches_original_call_and_checkpoint():
    model = WaveformTransformer(4).eval()
    x = torch.randn(2, 12, 65)
    mask = torch.ones(2, 65, dtype=torch.bool)
    with torch.no_grad():
        torch.testing.assert_close(model(x), model(x, mask), rtol=0, atol=0)
    restored = WaveformTransformer(4).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    mask[0, 33:] = False
    with torch.no_grad():
        torch.testing.assert_close(model(x, mask), restored(x, mask), rtol=0, atol=0)


def test_padding_values_cannot_change_predictions():
    model = WaveformTransformer(3).eval()
    x = torch.randn(2, 12, 129)
    mask = torch.arange(129)[None, :] < torch.tensor([65, 100])[:, None]
    contaminated = x.masked_fill(~mask[:, None, :], 10000)
    with torch.no_grad():
        torch.testing.assert_close(model(x, mask), model(contaminated, mask), rtol=0, atol=0)


def test_padded_tokens_do_not_change_predictions():
    # Same valid signal, different amounts of trailing padding -> same output.
    model = WaveformTransformer(3, patch_size=10, dropout=0).eval()
    short = torch.randn(1, 12, 100)
    long = torch.cat([short, torch.zeros(1, 12, 200)], dim=2)
    long_mask = torch.arange(300)[None, :] < 100
    with torch.no_grad():
        torch.testing.assert_close(model(short), model(long, long_mask), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('kind', ['float', 'shape', 'empty', 'hole', 'left_padding'])
def test_invalid_time_mask(kind):
    mask = torch.ones(1, 65, dtype=torch.bool)
    if kind == 'float':
        mask = mask.float()
    elif kind == 'shape':
        mask = mask[:, :-1]
    elif kind == 'empty':
        mask[:] = False
    elif kind == 'hole':
        mask[:, 20] = False
    else:
        mask[:, 0] = False
    with pytest.raises(ValueError, match='time_mask'):
        WaveformTransformer(2)(torch.randn(1, 12, 65), mask)


@pytest.mark.parametrize('missing', ['waveform', 'time_mask', 'labels'])
def test_batch_requires_shared_keys(missing):
    from scripts.check_rescnn import check_batch
    batch = dict(waveform=torch.randn(1, 12, 65), labels=torch.zeros(1, 2),
                 time_mask=torch.ones(1, 65, dtype=torch.bool))
    del batch[missing]
    with pytest.raises(ValueError, match='Missing A batch key'):
        check_batch(WaveformTransformer(2), batch)


class _TrainerFixture(Dataset):
    """Synthetic A-style records, one of them half padded."""

    def __len__(self):
        return 4

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(i)
        x = torch.randn(12, 5000, generator=g)
        valid = 2500 if i == 0 else 5000
        time_mask = torch.arange(5000) < valid
        x[:, ~time_mask] = 0
        return {'waveform': x, 'labels': torch.tensor([1., 0., 0., 1.]), 'time_mask': time_mask,
                'label_mask': torch.ones(4), 'record_key': f'Georgia/E{i:05d}',
                'metadata': {'record_id': f'E{i:05d}', 'dataset_id': 'Georgia'}}


@pytest.mark.parametrize('strategy', ['standard', 'structured_lead_dropout'])
def test_transformer_through_shared_trainer(strategy):
    from src.training.losses import build_multilabel_loss
    from src.training.trainer import Trainer
    model = WaveformTransformer(4)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    trainer = Trainer(model=model, optimizer=optimizer, criterion=build_multilabel_loss(),
                      device='cpu', training_strategy=strategy, lead_sampling_seed=42)
    loader = DataLoader(_TrainerFixture(), batch_size=2, shuffle=False)
    assert trainer.train_epoch(loader)['loss'] > 0
    for lead_count in (12, 6, 4, 3, 2):
        prediction = trainer.predict(loader, lead_count=lead_count)
        assert prediction['y_prob'].shape == (4, 4)
        assert torch.isfinite(prediction['y_prob']).all()
        assert prediction['record_key'][0] == 'Georgia/E00000'


def test_real_smoke_model_factory_uses_committed_architecture_configs():
    from scripts.real_smoke import _build_smoke_model
    from src.models.residual_cnn import ResidualCNN
    cnn = _build_smoke_model("residual_cnn", 4)
    transformer = _build_smoke_model("waveform_transformer", 4)
    assert isinstance(cnn, ResidualCNN)
    assert isinstance(transformer, WaveformTransformer)
    assert cnn.num_classes == transformer.num_classes == 4
