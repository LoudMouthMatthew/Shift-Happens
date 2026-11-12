"""Evaluate saved predictions: python -m scripts.evaluate --help."""
import argparse
import csv
from pathlib import Path

from src.evaluation.results import evaluate_files, THRESHOLD_POLICIES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', nargs='+', help='Ten NPZs: val/test at 12/6/4/3/2 leads')
    parser.add_argument('--output-dir', type=Path, help='New results directory (must not exist)')
    parser.add_argument('--threshold-policy', choices=THRESHOLD_POLICIES)
    parser.add_argument('--plot-only', type=Path, help='Regenerate figure from an existing results directory')
    args = parser.parse_args()
    from src.evaluation.plots import plot_results
    if args.plot_only:
        if args.predictions or args.output_dir or args.threshold_policy:
            parser.error('--plot-only cannot be combined with evaluation arguments')
        import json
        meta = json.loads((args.plot_only / 'evaluation.json').read_text())
        with (args.plot_only / 'results.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        output = args.plot_only
    else:
        if not args.predictions or not args.output_dir or not args.threshold_policy:
            parser.error('--predictions, --output-dir and --threshold-policy are required')
        rows = evaluate_files(args.predictions, args.output_dir, threshold_policy=args.threshold_policy)
        import json
        output = args.output_dir
        meta = json.loads((output / 'evaluation.json').read_text())
    exp = meta['experiment']
    mode = 'Smoke subset' if exp['smoke'] else 'Full frozen split'
    plot_results(rows, output / 'auroc_vs_leads.png',
                 title=f"{exp['held_out_dataset']} — {mode}")
    print(f'Saved evaluation in {output}')


if __name__ == '__main__':
    main()
