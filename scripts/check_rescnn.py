"""Person C one-batch acceptance check, not an experiment training loop.

Run from repo root: python -m scripts.check_rescnn --num-classes 4
For A's preprocessed batch: add --batch /path/to/batch.pt (see doc/person_c.md).
"""
import argparse
import json
from pathlib import Path

import torch
import yaml
from torch import nn

from src.models.residual_cnn import ResidualCNN, count_trainable_parameters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/rescnn.yaml'))
    parser.add_argument('--num-classes', type=int, required=True)
    parser.add_argument('--batch', type=Path)
    parser.add_argument('--length', type=int, default=5000)
    parser.add_argument('--batch-size', type=int, default=2)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(1)
    config = yaml.safe_load(args.config.read_text())['model']
    if config['num_classes'] not in (None, args.num_classes):
        raise ValueError('Config num_classes disagrees with --num-classes')
    model = ResidualCNN(**{**config, 'num_classes': args.num_classes})
    if args.batch:
        data = torch.load(args.batch, map_location='cpu', weights_only=True)
        x, y = data['waveforms'], data['labels']
        source = 'provided batch (provenance must be verified with A/B)'
    else:
        x = torch.randn(args.batch_size, 12, args.length)
        y = torch.randint(0, 2, (args.batch_size, args.num_classes)).float()
        source = 'synthetic; not evidence of real-data acceptance'
    if not x.is_floating_point() or not y.is_floating_point():
        raise ValueError('Waveforms and labels must be floating point')
    if x.ndim != 3 or y.shape != (x.shape[0], args.num_classes):
        raise ValueError('Expected waveforms [B,12,T], labels [B,K]')
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError('Batch contains NaN or infinity')
    if not ((y == 0) | (y == 1)).all():
        raise ValueError('Expected binary multi-label targets')
    x, y = x.float(), y.float()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    before = model.classifier.weight.detach().clone()
    logits = model(x)
    loss = nn.BCEWithLogitsLoss()(logits, y)
    if not torch.isfinite(logits).all() or not torch.isfinite(loss):
        raise RuntimeError('Non-finite forward pass')
    loss.backward()
    if any(p.grad is None or not torch.isfinite(p.grad).all()
           for p in model.parameters()):
        raise RuntimeError('Missing or non-finite gradient')
    optimizer.step()
    if torch.equal(before, model.classifier.weight):
        raise RuntimeError('Classifier weights did not update')
    print(json.dumps(dict(source=source, input_shape=list(x.shape),
                          output_shape=list(logits.shape),
                          trainable_parameters=count_trainable_parameters(model),
                          loss=loss.item(), forward_backward_update='passed'), indent=2))


if __name__ == '__main__':
    main()
