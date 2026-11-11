"""Shared evaluation contracts for prediction bundles.

This module validates interfaces between training/model code and downstream
metrics/evaluation code. It intentionally does not implement project metrics or
threshold fitting; those remain owned by the evaluation implementation.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

ALLOWED_LEAD_COUNTS = (12, 6, 4, 3, 2)


def validate_prediction_bundle(
    bundle: Mapping[str, Any],
    *,
    allowed_lead_counts: Sequence[int] = ALLOWED_LEAD_COUNTS,
    require_unique_record_keys: bool = True,
) -> dict[str, Any]:
    """Validate and return a prediction bundle without changing its contents.

    Required fields:
      y_true: [N,K] targets. Unknown targets may be non-finite only where
              label_mask == 0.
      y_prob: [N,K] finite probabilities in [0,1].
      label_mask: [N,K] finite binary mask.
      record_key, record_id, dataset_id: one entry per record.
      lead_count: one allowed reduced-lead condition.

    This contract deliberately validates representation and provenance only. It
    does not compute AUROC/AUPRC/F1, choose thresholds, or decide how undefined
    class metrics should be aggregated.
    """
    if not isinstance(bundle, Mapping):
        raise TypeError("prediction bundle must be a mapping")

    required = {
        "y_true", "y_prob", "label_mask",
        "record_key", "record_id", "dataset_id", "lead_count",
    }
    missing = sorted(required.difference(bundle))
    if missing:
        raise ValueError(f"prediction bundle missing required fields: {missing}")

    y_true = bundle["y_true"]
    y_prob = bundle["y_prob"]
    label_mask = bundle["label_mask"]
    if not all(isinstance(x, Tensor) for x in (y_true, y_prob, label_mask)):
        raise TypeError("y_true, y_prob, and label_mask must be torch tensors")
    if y_true.ndim != 2:
        raise ValueError("y_true must have shape [N,K]")
    if y_prob.shape != y_true.shape or label_mask.shape != y_true.shape:
        raise ValueError("y_true, y_prob, and label_mask must have identical [N,K] shapes")
    if y_true.shape[0] == 0 or y_true.shape[1] == 0:
        raise ValueError("prediction bundle must contain at least one record and label")

    if not torch.isfinite(y_prob).all():
        raise ValueError("y_prob must be finite")
    if ((y_prob < 0) | (y_prob > 1)).any():
        raise ValueError("y_prob must contain probabilities in [0,1]")

    if not torch.isfinite(label_mask).all() or not torch.all((label_mask == 0) | (label_mask == 1)):
        raise ValueError("label_mask must be finite binary")
    known = label_mask.bool()
    if known.any():
        known_targets = y_true[known]
        if not torch.isfinite(known_targets).all() or not torch.all((known_targets == 0) | (known_targets == 1)):
            raise ValueError("known y_true entries must be finite binary")
    if not known.any():
        raise ValueError("prediction bundle contains no known targets")

    n = y_true.shape[0]
    for field in ("record_key", "record_id", "dataset_id"):
        values = bundle[field]
        if not isinstance(values, (list, tuple)) or len(values) != n:
            raise ValueError(f"{field} must contain one entry per record")

    record_keys = list(bundle["record_key"])
    if any(key is None or not isinstance(key, str) or not key for key in record_keys):
        raise ValueError("record_key entries must be nonempty strings")
    if require_unique_record_keys and len(set(record_keys)) != len(record_keys):
        raise ValueError("record_key entries must be unique within one prediction bundle")

    lead_count = bundle["lead_count"]
    allowed = tuple(int(x) for x in allowed_lead_counts)
    if isinstance(lead_count, bool) or not isinstance(lead_count, int) or lead_count not in allowed:
        raise ValueError(f"lead_count must be one of {allowed}")

    return dict(bundle)


def validate_threshold_fit_split(*, split: str, development_only: bool = True) -> None:
    """Guard threshold fitting against held-out/test leakage.

    Project methodology requires F1 thresholds to be fit using development
    validation data and fixed before held-out evaluation. This helper validates
    the fitting split only; it does not select or apply thresholds.
    """
    if not isinstance(split, str):
        raise TypeError("split must be a string")
    normalized = split.strip().lower()
    if development_only and normalized != "val":
        raise ValueError("threshold fitting is restricted to development validation split 'val'")
