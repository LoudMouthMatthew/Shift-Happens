"""Person F baseline commands; python -m scripts.run_xgboost --help."""
import argparse
from pathlib import Path


def main():
    from src.baselines.xgboost_baseline import extract_cache, run_baseline
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    extract = commands.add_parser('extract', help="Cache fixed features using A's loader and E's lead masks")
    run = commands.add_parser('run', help='Fit from cached features and produce verified evaluation')
    for command in (extract, run):
        command.add_argument('--holdout', required=True, choices=['Ningbo','PTB-XL','Georgia','Chapman-Shaoxing'])
        command.add_argument('--smoke', action='store_true', help="Use B's frozen 700/150/150 smoke subset")
        command.add_argument('--output-dir', required=True, type=Path)
    extract.add_argument('--data-root', required=True, type=Path)
    extract.add_argument('--chunk-size', default=256, type=int,
                         help='Records per durable extraction chunk (default: 256)')
    extract.add_argument('--resume', action='store_true',
                         help='Validate and continue an existing resumable extraction directory')
    run.add_argument('--feature-dir', required=True, type=Path)
    run.add_argument('--seed', default=42, type=int)
    run.add_argument('--threshold-policy', required=True, choices=['shared-12','per-lead'])
    run.add_argument('--resume', action='store_true',
                     help='Validate and continue saved baseline models, predictions and evaluation')
    args = parser.parse_args()
    if args.command == 'extract':
        extract_cache(held_out_dataset=args.holdout, smoke=args.smoke,
                      data_root=args.data_root, output_dir=args.output_dir,
                      chunk_size=args.chunk_size, resume=args.resume)
    else:
        run_baseline(held_out_dataset=args.holdout, smoke=args.smoke, seed=args.seed,
                     feature_dir=args.feature_dir, output_dir=args.output_dir,
                     threshold_policy=args.threshold_policy, resume=args.resume)
    print(f'Saved {args.command} outputs in {args.output_dir}')


if __name__ == '__main__':
    main()
