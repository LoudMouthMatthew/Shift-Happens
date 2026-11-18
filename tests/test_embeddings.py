import copy

import pytest
import torch

from src.models.embeddings import extract_embeddings
from src.models.residual_cnn import ResidualCNN
from src.models.waveform_transformer import WaveformTransformer
from src.masking.lead_masks import apply_lead_mask


@pytest.fixture(params=['cnn', 'transformer'])
def model(request):
    torch.manual_seed(19)
    if request.param == 'cnn':
        return ResidualCNN(4, stem_channels=4, channels=(8, 16)).eval()
    return WaveformTransformer(4, patch_size=8, d_model=16, num_layers=1,
                               num_heads=2, ff_dim=32, max_length=64).eval()


@pytest.fixture
def batch():
    return dict(waveform=torch.randn(2, 12, 64),
                time_mask=torch.arange(64)[None, :] < torch.tensor([[47], [64]]),
                record_key=['Georgia/z', 'PTB-XL/a'])


@pytest.mark.parametrize('leads', [12, 6, 4, 3, 2])
def test_extraction_contract(model, batch, leads):
    state = copy.deepcopy(model.state_dict())
    original = batch['waveform'].clone()
    result = extract_embeddings(model, [batch], lead_count=leads)
    repeat = extract_embeddings(model, [batch], lead_count=leads)
    assert result.record_keys == tuple(batch['record_key'])
    assert result.lead_count == leads and len(result.lead_names) == leads
    assert result.embeddings.shape == (2, 16)
    assert not result.embeddings.requires_grad and not result.embeddings.is_inference()
    torch.testing.assert_close(result.embeddings, repeat.embeddings, rtol=0, atol=0)
    x = apply_lead_mask(batch['waveform'], leads)
    with torch.no_grad():
        expected = model(x, batch['time_mask'])
        actual = model.classifier(model.dropout(result.embeddings))
    torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    torch.testing.assert_close(batch['waveform'], original, rtol=0, atol=0)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, state[key], rtol=0, atol=0)
    # Features can feed a trainable probe without inference-tensor errors.
    probe = torch.nn.Linear(16, 2)
    probe(result.embeddings).sum().backward()
    assert probe.weight.grad is not None


def test_order_and_checkpoint_roundtrip(model, batch, tmp_path):
    singles = [{key: value[i:i+1] for key, value in batch.items()} for i in [1, 0]]
    result = extract_embeddings(model, singles, lead_count=2)
    assert result.record_keys == ('PTB-XL/a', 'Georgia/z')
    path = tmp_path / 'state.pt'
    torch.save(model.state_dict(), path)
    restored = copy.deepcopy(model)
    restored.load_state_dict(torch.load(path, weights_only=True), strict=True)
    other = extract_embeddings(restored, singles, lead_count=2)
    torch.testing.assert_close(result.embeddings, other.embeddings, rtol=0, atol=0)


def test_errors(model, batch):
    with pytest.raises(ValueError, match='empty'):
        extract_embeddings(model, [], lead_count=12)
    with pytest.raises(ValueError, match='Duplicate'):
        extract_embeddings(model, [batch, batch], lead_count=12)
    for count in [5, True, 2.0]:
        with pytest.raises(ValueError, match='lead_count'):
            extract_embeddings(model, [batch], lead_count=count)
    for ids in [['x'], ['x', 'y'], 'xx']:
        with pytest.raises(ValueError):
            extract_embeddings(model, [dict(batch, record_key=ids)], lead_count=12)
    model.train()
    with pytest.raises(ValueError, match='eval'):
        extract_embeddings(model, [batch], lead_count=12)
    assert model.training


def test_padding_and_labels_ignored(model, batch):
    result = extract_embeddings(model, [batch], lead_count=4)
    changed = batch['waveform'].masked_fill(~batch['time_mask'][:, None, :], 999)
    other = extract_embeddings(model, [dict(batch, waveform=changed, labels='unused')], lead_count=4)
    torch.testing.assert_close(result.embeddings, other.embeddings, rtol=0, atol=0)


def test_invalid_waveform_and_mask(model, batch):
    bad = batch['waveform'].clone()
    bad[0, 0, 0] = float('nan')
    with pytest.raises(ValueError, match='finite'):
        extract_embeddings(model, [dict(batch, waveform=bad)], lead_count=12)
    for mask in [torch.zeros_like(batch['time_mask']), batch['time_mask'].float()]:
        with pytest.raises(ValueError, match='time_mask'):
            extract_embeddings(model, [dict(batch, time_mask=mask)], lead_count=12)
    model.dropout.train()
    with pytest.raises(ValueError, match='eval'):
        extract_embeddings(model, [batch], lead_count=12)


def test_default_embedding_dimensions():
    for model, dim in [(ResidualCNN(4), 256), (WaveformTransformer(4), 128)]:
        model.eval()
        batch = dict(waveform=torch.randn(1, 12, 64),
                     time_mask=torch.ones(1, 64, dtype=torch.bool),
                     record_key=['synthetic/one'])
        assert extract_embeddings(model, [batch], lead_count=12).embeddings.shape == (1, dim)
