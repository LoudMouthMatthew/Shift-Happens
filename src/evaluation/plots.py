"""Regenerate an AUROC robustness figure from saved long-form results."""
from __future__ import annotations

import math
from pathlib import Path


def plot_results(rows, output, *, title):
    """One dataset per figure; undefined AUROC stays a visible gap. No smoothing."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    groups, holdouts = {}, set()
    for row in rows:
        if row['diagnosis'] != 'macro' or row['metric'] != 'auroc':
            continue
        holdouts.add(row['held_out_dataset'])
        key = (row['architecture'], row['training_strategy'], int(row['seed']))
        group = groups.setdefault(key, {})
        lead = int(row['lead_count'])
        if lead in group:
            raise ValueError('Duplicate plot point; keep experiments separate')
        group[lead] = float(row['value'])
    if len(holdouts) != 1 or not groups:
        raise ValueError('Plot needs macro AUROC for exactly one held-out dataset')
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (arch, strategy, seed), values in sorted(groups.items()):
        leads = sorted(values)
        ax.plot(leads, [values[n] for n in leads], marker='o', label=f'{arch}, {strategy}, seed {seed}')
    ax.set(xticks=[2, 3, 4, 6, 12], ylim=(-0.02, 1.02), xlabel='Number of available leads',
           ylabel='Macro AUROC', title=title)
    if not any(math.isfinite(v) for group in groups.values() for v in group.values()):
        ax.text(.5, .5, 'AUROC undefined for all labels', ha='center', transform=ax.transAxes)
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    output = Path(output)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output
