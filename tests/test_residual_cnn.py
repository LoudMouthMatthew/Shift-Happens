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
    torch.save({'waveforms': torch.randn(1, 12, 65),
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
    torch.save({'waveforms': x, 'labels': y}, path)
    monkeypatch.setattr('sys.argv', ['check_rescnn', '--num-classes', '3',
                                   '--batch', str(path)])
    with pytest.raises(ValueError):
        main()
