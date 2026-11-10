"""Person C interface, optimizer, masking compatibility and checkpoint tests."""
import io

import pytest
import torch
from torch import nn
import yaml

from src.models.residual_cnn import ResidualCNN, count_trainable_parameters


@pytest.fixture(autouse=True)
def reproducible_cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize('batch,length,classes', [(1, 64, 1), (3, 65, 4),
                                                  (1, 5000, 7), (2, 5001, 3)])
def test_forward_backward_and_update(batch, length, classes):
    model = ResidualCNN(classes)
    x = torch.randn(batch, 12, length)
    y = torch.randint(0, 2, (batch, classes)).float()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    before = model.stem[0].weight.detach().clone()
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
    assert not torch.equal(before, model.stem[0].weight)


def test_raw_logits_not_sigmoid():
    model = ResidualCNN(2).eval()
    with torch.no_grad():
        model.classifier.weight.zero_()
        model.classifier.bias.copy_(torch.tensor([-2., 3.]))
        actual = model(torch.zeros(1, 12, 64))
    torch.testing.assert_close(actual, torch.tensor([[-2., 3.]]))


def test_zero_channels_and_all_zero_input_are_finite():
    # Compatibility only: E's official mask function owns lead selection.
    model = ResidualCNN(3)
    for remaining in (12, 6, 4, 3, 2, 0):
        x = torch.randn(1, 12, 65)
        x[:, remaining:] = 0
        logits = model(x)
        assert logits.shape == (1, 3)
        assert torch.isfinite(logits).all()


def test_eval_repeatability_and_checkpoint_roundtrip():
    model = ResidualCNN(4).eval()
    x = torch.randn(2, 12, 129)
    with torch.no_grad():
        expected = model(x)
        torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    restored = ResidualCNN(4).eval()
    restored.load_state_dict(torch.load(buffer, weights_only=True))
    with torch.no_grad():
        torch.testing.assert_close(restored(x), expected, rtol=0, atol=0)


def test_parameter_count_and_config():
    from pathlib import Path
    config = yaml.safe_load((Path(__file__).resolve().parents[1] /
                             'configs/rescnn.yaml').read_text())
    assert config['model']['num_classes'] is None
    model = ResidualCNN(**{**config['model'], 'num_classes': 4})
    # Independent shape-based parameter budget: convs, BN affine and linear.
    expected = 12 * 32 * 15 + 2 * 32
    previous = 32
    for channel in (64, 128, 256, 256):
        expected += previous * channel * 9 + channel * channel * 9
        expected += 4 * channel + previous * channel
        previous = channel
    expected += 256 * 4 + 4
    assert count_trainable_parameters(model) == expected
    assert model.min_input_length == 64
    small = ResidualCNN(2, stem_channels=8, channels=(8, 16))
    assert small(torch.randn(1, 12, 32)).shape == (1, 2)


@pytest.mark.parametrize('shape', [(12, 64), (1, 6, 64), (0, 12, 64),
                                   (1, 12, 63), (1, 12, 64, 1)])
def test_invalid_shape(shape):
    with pytest.raises(ValueError):
        ResidualCNN(4)(torch.zeros(shape))


def test_integer_input_rejected():
    with pytest.raises(TypeError):
        ResidualCNN(4)(torch.zeros(1, 12, 64, dtype=torch.int64))


@pytest.mark.parametrize('kwargs', [dict(num_classes=None), dict(num_classes=0),
    dict(num_classes=True), dict(channels=()), dict(channels=(0,)),
    dict(stem_kernel_size=14), dict(kernel_size=8), dict(dropout=1),
    dict(dropout=float('nan'))])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        ResidualCNN(**{'num_classes': 4, **kwargs})


def test_provided_batch_acceptance_path(tmp_path, monkeypatch, capsys):
    from scripts.check_rescnn import main
    path = tmp_path / 'synthetic_fixture.pt'
    torch.save({'waveform': torch.randn(1, 12, 65),
                'time_mask': torch.ones(1, 65, dtype=torch.bool),
                'labels': torch.tensor([[0., 1., 0.]])}, path)
    monkeypatch.setattr('sys.argv', ['check_rescnn', '--num-classes', '3',
                                   '--batch', str(path)])
    main()
    assert '"forward_backward_update": "passed"' in capsys.readouterr().out


@pytest.mark.parametrize('invalid', ['nan_waveform', 'nan_label', 'nonbinary', 'wrong_k'])
def test_acceptance_rejects_bad_batch(tmp_path, monkeypatch, invalid):
    from scripts.check_rescnn import main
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
    monkeypatch.setattr('sys.argv', ['check_rescnn', '--num-classes', '3',
                                   '--batch', str(path)])
    with pytest.raises(ValueError):
        main()


@pytest.mark.parametrize('length,valid', [(64, 1), (65, 33), (5000, 2500), (5001, 2501)])
def test_time_mask_forward_backward(length, valid):
    model = ResidualCNN(4)
    x = torch.randn(1, 12, length, requires_grad=True)
    mask = torch.arange(length)[None, :] < valid
    output = model(x, time_mask=mask)
    assert output.shape == (1, 4) and torch.isfinite(output).all()
    output.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert not x.grad[:, :, valid:].any()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_full_mask_matches_original_call_and_checkpoint():
    model = ResidualCNN(4).eval()
    x = torch.randn(2, 12, 65)
    mask = torch.ones(2, 65, dtype=torch.bool)
    with torch.no_grad():
        torch.testing.assert_close(model(x), model(x, mask), rtol=0, atol=0)
    restored = ResidualCNN(4).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    mask[0, 33:] = False
    with torch.no_grad():
        torch.testing.assert_close(model(x, mask), restored(x, mask), rtol=0, atol=0)


def test_padding_values_cannot_change_predictions():
    model = ResidualCNN(3).eval()
    x = torch.randn(2, 12, 129)
    mask = torch.arange(129)[None, :] < torch.tensor([65, 100])[:, None]
    contaminated = x.masked_fill(~mask[:, None, :], 10000)
    with torch.no_grad():
        torch.testing.assert_close(model(x, mask), model(contaminated, mask), rtol=0, atol=0)


def test_pool_excludes_invalid_features_with_negative_valid_values():
    model = ResidualCNN(1, dropout=0).eval()
    # T=65 yields 3 features. Valid length=33 yields ceil(33/32)=2.
    def replace_features(module, inputs, output):
        features = torch.full_like(output, -3.)
        features[:, :, 1] = -2.
        features[:, :, 2] = 1000.
        return features
    handle = model.blocks.register_forward_hook(replace_features)
    with torch.no_grad():
        model.classifier.weight.fill_(1 / 256)
        model.classifier.bias.zero_()
        mask = torch.arange(65)[None, :] < 33
        torch.testing.assert_close(model(torch.zeros(1, 12, 65), mask), torch.tensor([[-2.]]))
    handle.remove()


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
        ResidualCNN(2)(torch.randn(1, 12, 65), mask)


@pytest.mark.parametrize('missing', ['waveform', 'time_mask', 'labels'])
def test_batch_requires_shared_keys(missing):
    from scripts.check_rescnn import check_batch
    batch = dict(waveform=torch.randn(1, 12, 65), labels=torch.zeros(1, 2),
                 time_mask=torch.ones(1, 65, dtype=torch.bool))
    del batch[missing]
    with pytest.raises(ValueError, match='Missing A batch key'):
        check_batch(ResidualCNN(2), batch)


def test_batch_rejects_future_masked_labels():
    from scripts.check_rescnn import check_batch
    batch = dict(waveform=torch.randn(1, 12, 65), labels=torch.zeros(1, 2),
                 time_mask=torch.ones(1, 65, dtype=torch.bool), label_mask=torch.zeros(1, 2))
    with pytest.raises(ValueError, match='all-one'):
        check_batch(ResidualCNN(2), batch)
