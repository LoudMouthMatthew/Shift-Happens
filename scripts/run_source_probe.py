"""Offline saved-embedding probe; python -m scripts.run_source_probe --help."""
import argparse
from pathlib import Path

from src.analysis.source_probe import run_source_probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-embeddings', type=Path, required=True)
    parser.add_argument('--eval-embeddings', type=Path, required=True, help='Canonical development val bundle')
    parser.add_argument('--output-dir', type=Path, required=True, help='New directory; overwrite/resume not supported')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    result = run_source_probe(args.train_embeddings, args.eval_embeddings, args.output_dir, seed=args.seed)
    print(f"Probe validation balanced accuracy: {result.report['metrics']['balanced_accuracy']:.4f}")
    print(f"Saved source-probe outputs in {args.output_dir}")


if __name__ == '__main__':
    main()
