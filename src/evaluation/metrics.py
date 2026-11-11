"""Multi-label metrics for Person F; inputs are probabilities, never logits.

AUPRC means sklearn's non-interpolated average precision (AP). AUROC and AP
are NaN for labels without both observed classes. Macro rank metrics average
only defined labels; *_valid_classes records that denominator. An entirely
undefined macro is NaN, so Trainer rejects it as a checkpoint monitor.
F1 uses zero_division=0 on observed labels, including single-class labels; an
entirely masked label is NaN. No thresholds are learned by compute_metrics.
"""
from __future__ import annotations

from collections.abc import Sequence
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def _array(value) -> np.ndarray:
    # Accept CPU/CUDA tensors without making torch a metrics dependency.
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    try:
        return np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Metric inputs must be numeric arrays") from exc


def _inputs(y_true, y_prob, label_mask):
    y, p = _array(y_true), _array(y_prob)
    if y.ndim != 2 or p.shape != y.shape or 0 in y.shape:
        raise ValueError("y_true and y_prob must have the same nonempty [N,K] shape")
    if label_mask is None:
        observed = np.ones(y.shape, dtype=bool)
    else:
        mask = _array(label_mask)
        if mask.shape != y.shape or not np.isin(mask, [0, 1]).all():
            raise ValueError("label_mask must be binary with shape [N,K]")
        observed = mask.astype(bool)
    if not np.isin(y[observed], [0, 1]).all():
        raise ValueError("Observed y_true values must be finite binary labels")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("y_prob must contain finite probabilities in [0,1]")
    return y, p, observed


def _thresholds(value, k):
    result = _array(value)
    if result.ndim == 0:
        result = np.full(k, float(result))
    if result.shape != (k,) or not np.isfinite(result).all() or ((result < 0) | (result > 1)).any():
        raise ValueError("thresholds must be a scalar or [K] finite values in [0,1]")
    return result


def compute_metrics(y_true, y_prob, label_mask=None, *, thresholds=None,
                    label_names: Sequence[str] | None = None) -> dict[str, float]:
    """Trainer callback returning macro_auroc and per-label diagnostics.

    Frozen thresholds enable F1 (prediction >= threshold). Omitting thresholds
    returns rank metrics only, without fitting thresholds during validation.
    Pass B's label_columns() as label_names; defaults are label_0, label_1, etc.
    All returned values are scalars; valid-class counts expose macro denominators.
    """
    y, p, observed = _inputs(y_true, y_prob, label_mask)
    k = y.shape[1]
    names = [f"label_{i}" for i in range(k)] if label_names is None else list(label_names)
    if (len(names) != k or any(not isinstance(n, str) or not n for n in names)
            or len(set(names)) != k):
        raise ValueError("label_names must contain K unique nonempty strings")
    cutoffs = None if thresholds is None else _thresholds(thresholds, k)
    values = {"auroc": [], "auprc": []}
    if cutoffs is not None:
        values["f1"] = []
    result = {}
    for j, name in enumerate(names):
        target, score = y[observed[:, j], j], p[observed[:, j], j]
        count, positives = target.size, int(target.sum())
        result[f"{name}/n_observed"] = float(count)
        result[f"{name}/n_positive"] = float(positives)
        result[f"{name}/n_negative"] = float(count - positives)
        valid = 0 < positives < count
        values["auroc"].append(float(roc_auc_score(target, score)) if valid else float("nan"))
        values["auprc"].append(float(average_precision_score(target, score)) if valid else float("nan"))
        if cutoffs is not None:
            values["f1"].append(float(f1_score(target, score >= cutoffs[j], zero_division=0))
                                if count else float("nan"))
    for metric, per_class in values.items():
        for name, value in zip(names, per_class):
            result[f"{name}/{metric}"] = value
        finite = np.isfinite(per_class)
        result[f"macro_{metric}"] = float(np.mean(np.asarray(per_class)[finite])) if finite.any() else float("nan")
        result[f"{metric}_valid_classes"] = float(finite.sum())
    return result


def select_f1_thresholds(y_val, p_val, label_mask=None, *, fallback=0.5) -> np.ndarray:
    """Fit per-label cutoffs from DEVELOPMENT VALIDATION predictions only.

    Caller must verify split provenance. Save thresholds and apply unchanged to
    test. Search unique scores plus fallback with >= decisions. Ties prefer the
    cutoff closest to fallback, then the larger cutoff. Labels with no observed
    examples or only one class use fallback; metric counts expose those cases.
    Runtime is O(K*N log N), with no random state or input mutation.
    """
    y, p, observed = _inputs(y_val, p_val, label_mask)
    default = _thresholds(fallback, 1)[0]
    output = np.full(y.shape[1], default)
    for j in range(y.shape[1]):
        target, score = y[observed[:, j], j], p[observed[:, j], j]
        positives = int(target.sum())
        if positives == 0 or positives == target.size:
            continue
        order = np.argsort(score, kind="stable")
        sorted_scores, sorted_y = score[order], target[order]
        candidates = np.unique(np.append(sorted_scores, default))
        start = np.searchsorted(sorted_scores, candidates, side="left")
        prefix = np.concatenate(([0.], np.cumsum(sorted_y)))
        tp = positives - prefix[start]
        f1 = 2 * tp / (positives + target.size - start)
        best = candidates[f1 == f1.max()]
        output[j] = min(best, key=lambda t: (abs(t - default), -t))
    return output
