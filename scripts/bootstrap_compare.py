"""Paired bootstrap of two saved held-out test bundles: python -m scripts.bootstrap_compare --help.

architecture: --reference = ResCNN test_<L>.npz,       --candidate = Transformer test_<L>.npz
strategy:     --reference = standard run's test_<L>.npz, --candidate = structured run's test_<L>.npz
lead:         --reference = a run's test_12.npz,          --candidate = the same run's test_<L>.npz
delta = candidate - reference. Resampling is fixed to manifest group_id clusters.
Intervals cover held-out test-sample variability for fixed models only; see
doc/bootstrap_analysis.md before interpreting them.
"""
import argparse
import sys
from pathlib import Path

from src.evaluation.bootstrap import COMPARISON_KINDS, paired_bootstrap, write_bootstrap


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('kind', choices=COMPARISON_KINDS)
    parser.add_argument('--reference', type=Path, required=True, help='Reference test bundle (.npz)')
    parser.add_argument('--candidate', type=Path, required=True, help='Candidate test bundle (.npz)')
    parser.add_argument('--seed', type=int, required=True, help='Bootstrap RNG seed (explicit, no default)')
    parser.add_argument('--output-dir', type=Path, required=True, help='New directory (must not exist)')
    parser.add_argument('--n-bootstrap', type=int, default=2000)
    parser.add_argument('--alpha', type=float, default=0.05, help='Two-sided; 0.05 gives 95%% intervals')
    parser.add_argument('--allow-degenerate', action='store_true',
                        help='Drop replicates where a metric is undefined (reported per row)')
    args = parser.parse_args(argv)
    try:
        result = paired_bootstrap(args.reference, args.candidate, kind=args.kind, seed=args.seed,
                                  n_bootstrap=args.n_bootstrap, alpha=args.alpha,
                                  allow_degenerate=args.allow_degenerate)
        rows = write_bootstrap(result, args.output_dir)
    except (ValueError, OSError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    for row in rows:
        if row['diagnosis'] == 'macro':
            print(f"macro {row['metric']}: reference {row['reference_value']:.4f} "
                  f"candidate {row['candidate_value']:.4f} delta {row['delta']:+.4f} "
                  f"[{row['ci_level']:.0%} CI {row['delta_ci_low']:+.4f}, {row['delta_ci_high']:+.4f}]")
    print(f'Saved bootstrap comparison in {args.output_dir}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
