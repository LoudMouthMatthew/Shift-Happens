"""Regression checks for the read-only validation-fold stability audit."""
from scripts.audit_validation_folds import audit_validation_folds
from src.data.splits import label_columns


def test_all_candidate_validation_folds_remain_evaluable():
    frame = audit_validation_folds()
    columns = label_columns()

    assert len(frame) == 4 * 7
    assert set(frame['val_fold']) == set(range(7))
    assert frame['val_fraction'].between(0.08, 0.20).all()

    # This mirrors B's existing evaluability floor while checking every possible
    # validation fold rather than only the saved fold-0 assignment.
    for column in columns:
        assert (frame[f'{column}_val_pos'] >= 30).all()
        assert (frame[f'{column}_val_neg'] >= 30).all()
        assert (frame[f'{column}_train_pos'] >= 30).all()
        assert (frame[f'{column}_train_neg'] >= 30).all()
