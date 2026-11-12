"""Reduced-lead AUROC change: current minus 12 leads (negative = degradation)."""
from __future__ import annotations

import math


def delta_auroc(rows):
    """Return delta_auroc rows; each diagnosis/run needs one unique 12-lead row.

    The evaluator enforces identical test records/masks across leads. NaNs stay
    NaN, rather than substituting zeros. Do not pool smoke and full results.
    """
    grouping = ('architecture', 'training_strategy', 'held_out_dataset', 'diagnosis', 'seed')
    groups = {}
    for row in rows:
        if row['metric'] != 'auroc':
            continue
        key = tuple(row[k] for k in grouping)
        lead = int(row['lead_count'])
        if lead not in (12, 6, 4, 3, 2):
            raise ValueError('Invalid lead_count')
        group = groups.setdefault(key, {})
        if lead in group:
            raise ValueError('Duplicate AUROC result for run/diagnosis/lead')
        value = float(row['value'])
        if not math.isnan(value) and (not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError('Invalid AUROC value')
        group[lead] = row
    result = []
    for group in groups.values():
        if 12 not in group:
            raise ValueError('Missing 12-lead AUROC reference')
        base = float(group[12]['value'])
        for row in group.values():
            result.append(dict(row, metric='delta_auroc', value=float(row['value']) - base))
    return result
