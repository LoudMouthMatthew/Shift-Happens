"""Person A real-batch preview; no label mapping, split creation or training.

Run from repository root: python -m scripts.preview_data --data-root /path/to/training
"""
import argparse
from torch.utils.data import DataLoader
from src.data.loader import ECGDataset, collate_ecg, read_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--manifest', default='manifests/data/dataset_manifest.csv.gz')
    parser.add_argument('--dataset', choices=['PTB-XL', 'Georgia', 'Chapman-Shaoxing', 'Ningbo'])
    parser.add_argument('--batch-size', type=int, default=2)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    rows = [row for row in read_manifest(args.manifest) if row['signal_eligible'] == '1'
            and (args.dataset is None or row['dataset'] == args.dataset)][:args.batch_size]
    if not rows:
        raise ValueError('No eligible preview records')
    batch = next(iter(DataLoader(ECGDataset(rows, args.data_root), batch_size=args.batch_size,
                                collate_fn=collate_ecg)))
    print('Waveform:', tuple(batch['waveform'].shape), batch['waveform'].dtype)
    print('Time mask:', tuple(batch['time_mask'].shape))
    print('Records:', batch['record_key'])
    print('Metadata:', batch['metadata'])
    print('Unlabeled ingestion preview only; training uses Person B-selected rows and labels.')


if __name__ == '__main__':
    main()
