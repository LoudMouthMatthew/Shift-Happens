"""Compatibility checks for saved production result consumers."""
from src.evaluation.results import LEAD_COUNTS, RESULT_COLUMNS, THRESHOLD_POLICIES


def test_required_result_columns_remain_available_and_ordered():
    required = (
        "architecture",
        "training_strategy",
        "held_out_dataset",
        "evaluation_split",
        "lead_count",
        "diagnosis",
        "metric",
        "value",
        "seed",
        "threshold_policy",
        "threshold_source",
        "checkpoint_sha256",
        "config_sha256",
    )
    assert all(column in RESULT_COLUMNS for column in required)
    assert tuple(column for column in RESULT_COLUMNS if column in required) == required


def test_five_lead_evaluation_contract_remains_explicit():
    assert LEAD_COUNTS == (12, 6, 4, 3, 2)
    assert "per-lead" in THRESHOLD_POLICIES
