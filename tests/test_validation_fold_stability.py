"""Regression checks for the read-only validation-fold stability audit."""
from src.data import labels as L
from src.data import splits as S
from scripts.audit_validation_folds import audit_validation_folds


def test_all_candidate_validation_folds_remain_evaluable():
    frame = audit_validation_folds()
    columns = S.label_columns()

    assert len(frame) == 4 * 7
    assert set(frame["val_fold"]) == set(range(7))
    assert frame["val_fraction"].between(0.08, 0.20).all()

    for column in columns:
        assert (frame[f"{column}_val_pos"] >= 30).all()
        assert (frame[f"{column}_val_neg"] >= 30).all()
        assert (frame[f"{column}_train_pos"] >= 30).all()
        assert (frame[f"{column}_train_neg"] >= 30).all()


def test_fast_audit_matches_b_canonical_fold_zero():
    """The optimized audit must reproduce B's original fold-0 implementation."""
    columns = S.label_columns()
    cfg = L.load_spec()["split"]
    record_labels = L.read_table(L.LABELS_DIR / "record_labels.csv.gz")
    included = record_labels[record_labels["training_eligible"] == "1"].copy()
    included["group_id"] = S.group_ids(included)

    roles = S.assign_train_val(
        included,
        columns,
        cfg["n_splits"],
        cfg["val_fold"],
        cfg["seed"],
        cfg["rare_stratum_min"],
    )
    audit = audit_validation_folds(record_labels, columns, cfg)

    for dataset in L.DATASETS:
        sub = included[included["dataset"] == dataset]
        val = sub.loc[roles.loc[sub.index] == "val"]
        row = audit[(audit["dataset"] == dataset) & (audit["val_fold"] == cfg["val_fold"])].iloc[0]
        assert int(row["n_val"]) == len(val)
        for column in columns:
            assert int(row[f"{column}_val_pos"]) == int(val[column].astype(int).sum())
