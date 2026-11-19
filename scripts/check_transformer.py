"""Person D one-training-batch acceptance check, not an experiment trainer.

Synthetic: python -m scripts.check_transformer --num-classes 4
Saved A batch: add --batch batch.pt (waveform, labels, time_mask).
Integrated A/B checkout: --data-root PATH --held-out Ningbo (K read from B).

Uses the same batch loader and batch checks as scripts/check_rescnn.py, so the
Transformer and the CNN are accepted on the exact same real mini-batch.
"""
import argparse
import json
from pathlib import Path

import torch
import yaml

from scripts.check_rescnn import check_batch, load_training_batch
from src.models.waveform_transformer import WaveformTransformer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/transformer.yaml'))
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
    model = WaveformTransformer(**{**config, 'num_classes': k})
    result = check_batch(model, batch)
    print(json.dumps(dict(source=source, architecture='waveform_transformer',
                          **context, **result), indent=2))


if __name__ == '__main__':
    main()
