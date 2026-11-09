"""Person C one-training-batch acceptance check, not an experiment trainer.

Synthetic: python -m scripts.check_rescnn --num-classes 4
Saved A batch: add --batch batch.pt (waveform, labels, time_mask).
Integrated A/B checkout: --data-root PATH --held-out Ningbo (K read from B).
"""
import argparse
import json
from pathlib import Path

import torch
import yaml
from torch import nn

from src.models.residual_cnn import ResidualCNN, count_trainable_parameters


def load_training_batch(data_root, held_out, batch_size):
    """Use A's loader and B's fixed train smoke split; no test-set reads/splitting.

    A/B modules and manifests must be available in the integrated checkout.
    Synthetic fixture integration tests exercise this exact path separately.
    """
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    try:
        from src.data.loader import ECGDataset, collate_ecg
        from src.data.splits import load_split, load_label_map, label_columns, mask_columns
    except ImportError as error:
        raise RuntimeError('A/B loader and splits must be integrated and their dependencies installed; '
                           'alternatively use --batch with an exported A batch') from error
    from torch.utils.data import DataLoader
    label_map = load_label_map()
    columns = label_columns(label_map)
    if label_map['K'] != len(columns):
        raise ValueError('Label map K disagrees with column count')
    rows = load_split(held_out, 'train', smoke=True).to_dict('records')
    if not rows or any(row['split'] != 'train' or row['dataset'] == held_out for row in rows):
        raise ValueError('Expected nonempty development train split with held-out dataset excluded')
    dataset = ECGDataset(rows, data_root=data_root, label_columns=columns,
                         label_mask_columns=mask_columns(label_map))
    batch = next(iter(DataLoader(dataset, batch_size=batch_size, shuffle=False,
                                num_workers=0, collate_fn=collate_ecg)))
    expected = [row['record_key'] for row in rows[:batch_size]]
    if batch['record_key'] != expected:
        raise ValueError('Loader record IDs disagree with manifest order')
    return batch, label_map, columns


def check_batch(model, batch):
    """Accept A's collate_ecg dictionary; verify v1 labels and one optimizer step."""
    for key in ('waveform', 'labels', 'time_mask'):
        if key not in batch:
            raise ValueError(f'Missing A batch key: {key}')
    x, y, time_mask = batch['waveform'], batch['labels'], batch['time_mask']
    if not x.is_floating_point() or not y.is_floating_point():
        raise ValueError('Waveforms and labels must be floating point')
    if x.ndim != 3 or y.shape != (x.shape[0], model.num_classes):
        raise ValueError('Expected waveforms [B,12,T], labels [B,K]')
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError('Batch contains NaN or infinity')
    if not ((y == 0) | (y == 1)).all():
        raise ValueError('Expected binary multi-label targets')
    if 'label_mask' in batch:
        mask = batch['label_mask']
        if mask.shape != y.shape or not (mask == 1).all():
            raise ValueError('This v1 acceptance check requires all-one label_mask; '
                             'future masked targets require E\'s masked loss')
    if 'record_key' in batch and len(batch['record_key']) != len(x):
        raise ValueError('record_key count does not match batch size')
    x, y = x.float(), y.float()
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    optimizer.zero_grad(set_to_none=True)
    before = model.classifier.weight.detach().clone()
    logits = model(x, time_mask=time_mask)
    loss = nn.BCEWithLogitsLoss()(logits, y)
    if not torch.isfinite(logits).all() or not torch.isfinite(loss):
        raise RuntimeError('Non-finite forward pass')
    loss.backward()
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise RuntimeError('Missing or non-finite gradient')
    optimizer.step()
    if torch.equal(before, model.classifier.weight):
        raise RuntimeError('Classifier weights did not update')
    return dict(input_shape=list(x.shape), output_shape=list(logits.shape),
                valid_samples=time_mask.sum(dim=1).tolist(),
                record_keys=batch.get('record_key', []),
                trainable_parameters=count_trainable_parameters(model),
                loss=loss.item(), forward_backward_update='passed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/rescnn.yaml'))
    parser.add_argument('--num-classes', type=int)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--batch', type=Path)
    inputs.add_argument('--data-root', type=Path)
    parser.add_argument('--held-out', choices=['PTB-XL', 'Georgia', 'Chapman-Shaoxing', 'Ningbo'])
    parser.add_argument('--length', type=int, default=5000)
    parser.add_argument('--batch-size', type=int, default=2)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if args.held_out and not args.data_root:
        parser.error('--held-out requires --data-root')
    torch.manual_seed(42)
    torch.set_num_threads(1)
    context = {}
    if args.data_root:
        if not args.held_out:
            parser.error('--data-root requires --held-out')
        batch, label_map, columns = load_training_batch(args.data_root, args.held_out, args.batch_size)
        k = label_map['K']
        if args.num_classes is not None and args.num_classes != k:
            raise ValueError('--num-classes disagrees with B label map')
        context = dict(held_out=args.held_out, split='train', smoke=True,
                       label_columns=columns, label_map_version=label_map['version'])
        source = 'A loader + B saved train smoke manifest'
    else:
        k = args.num_classes
        if k is None or k < 1:
            parser.error('--num-classes must be positive for synthetic or saved-batch mode')
        if args.batch:
            batch = torch.load(args.batch, map_location='cpu', weights_only=True)
            source = 'provided batch (provenance/label order must be verified with A/B)'
        else:
            batch = dict(waveform=torch.randn(args.batch_size, 12, args.length),
                         labels=torch.randint(0, 2, (args.batch_size, k)).float(),
                         time_mask=torch.ones(args.batch_size, args.length, dtype=torch.bool))
            source = 'synthetic; not evidence of real-data acceptance'
    config = yaml.safe_load(args.config.read_text())['model']
    if config['num_classes'] not in (None, k):
        raise ValueError('Config num_classes disagrees with target K')
    model = ResidualCNN(**{**config, 'num_classes': k})
    result = check_batch(model, batch)
    print(json.dumps(dict(source=source, **context, **result), indent=2))


if __name__ == '__main__':
    main()
