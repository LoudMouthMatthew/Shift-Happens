"""Audit stability of the seven possible development validation folds.

Diagnostic only: this never writes or replaces committed split manifests.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data import labels as L
from src.data import splits as S


def audit_validation_folds(record_labels=None, label_cols=None, split_cfg=None):
    """Return one summary row per dataset x candidate validation fold.

    This reproduces B's StratifiedGroupKFold inputs exactly, but computes the
    splitter once per dataset and inspects all folds from that single result.
    """
    record_labels = record_labels if record_labels is not None else L.read_table(
        L.LABELS_DIR / "record_labels.csv.gz")
    label_cols = list(label_cols or S.label_columns())
    split_cfg = dict(split_cfg or L.load_spec()["split"])

    included = record_labels[record_labels["training_eligible"] == "1"].copy()
    included["group_id"] = S.group_ids(included)
    rows = []
    n_splits = int(split_cfg["n_splits"])

    for dataset in L.DATASETS:
        sub = included[included["dataset"] == dataset].sort_values(
            "record_id", kind="mergesort")
        if sub.empty:
            raise ValueError(f"Empty included dataset: {dataset}")
        y = S.strat_keys(
            sub, label_cols, int(split_cfg["rare_stratum_min"])
        ).to_numpy()
        groups = sub["group_id"].to_numpy()
        splitter = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=int(split_cfg["seed"]),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            folds = list(splitter.split(np.zeros(len(sub)), y, groups))
        if len(folds) != n_splits:
            raise ValueError(f"Expected {n_splits} folds for {dataset}")

        for fold, (train_idx, val_idx) in enumerate(folds):
            train = sub.iloc[train_idx]
            val = sub.iloc[val_idx]
            if train.empty or val.empty:
                raise ValueError(f"Empty train/val partition for {dataset}, fold {fold}")
            if set(train["group_id"]) & set(val["group_id"]):
                raise ValueError(f"Group leakage for {dataset}, fold {fold}")

            row = {
                "dataset": dataset,
                "val_fold": fold,
                "n_total": len(sub),
                "n_train": len(train),
                "n_val": len(val),
                "val_fraction": len(val) / len(sub),
            }
            for column in label_cols:
                train_values = train[column].astype(int)
                val_values = val[column].astype(int)
                row[f"{column}_train_pos"] = int(train_values.sum())
                row[f"{column}_val_pos"] = int(val_values.sum())
                row[f"{column}_train_neg"] = int((1 - train_values).sum())
                row[f"{column}_val_neg"] = int((1 - val_values).sum())
                row[f"{column}_train_prev"] = float(train_values.mean())
                row[f"{column}_val_prev"] = float(val_values.mean())
            rows.append(row)

    result = pd.DataFrame(rows)
    expected = len(L.DATASETS) * n_splits
    if len(result) != expected:
        raise ValueError(f"Expected {expected} dataset/fold rows, got {len(result)}")
    return result


def main():
    frame = audit_validation_folds()
    label_cols = S.label_columns()
    summary = {
        "purpose": "diagnostic only; canonical saved manifests are unchanged",
        "datasets": L.DATASETS,
        "n_folds": int(frame["val_fold"].nunique()),
        "val_fraction_min": float(frame["val_fraction"].min()),
        "val_fraction_max": float(frame["val_fraction"].max()),
        "minimum_validation_positives": int(min(
            frame[f"{column}_val_pos"].min() for column in label_cols)),
        "minimum_validation_negatives": int(min(
            frame[f"{column}_val_neg"].min() for column in label_cols)),
        "maximum_abs_prevalence_gap": float(max(
            (frame[f"{column}_val_prev"] - frame[f"{column}_train_prev"]).abs().max()
            for column in label_cols)),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
