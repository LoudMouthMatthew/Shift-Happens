import pytest
import torch

from src.evaluation.contracts import (
    ALLOWED_LEAD_COUNTS,
    validate_prediction_bundle,
    validate_threshold_fit_split,
)


def bundle():
    return {
        "y_true": torch.tensor([[1., float("nan"), 0.], [0., 1., 1.]]),
        "y_prob": torch.tensor([[0.9, 0.2, 0.1], [0.3, 0.8, 0.7]]),
        "label_mask": torch.tensor([[1., 0., 1.], [1., 1., 1.]]),
        "record_key": ["PTB-XL/a", "Georgia/b"],
        "record_id": ["a", "b"],
        "dataset_id": ["PTB-XL", "Georgia"],
        "lead_count": 6,
    }


def test_valid_prediction_bundle_preserves_contents():
    original = bundle()
    validated = validate_prediction_bundle(original)
    assert validated.keys() == original.keys()
    assert validated["lead_count"] == 6
    torch.testing.assert_close(validated["y_prob"], original["y_prob"])
    assert tuple(ALLOWED_LEAD_COUNTS) == (12, 6, 4, 3, 2)


@pytest.mark.parametrize("field", [
    "y_true", "y_prob", "label_mask", "record_key",
    "record_id", "dataset_id", "lead_count",
])
def test_missing_required_prediction_field_rejected(field):
    value = bundle()
    del value[field]
    with pytest.raises(ValueError, match="missing required fields"):
        validate_prediction_bundle(value)


def test_unknown_target_may_be_nan_only_when_masked():
    value = bundle()
    validate_prediction_bundle(value)

    value = bundle()
    value["y_true"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="known y_true"):
        validate_prediction_bundle(value)


@pytest.mark.parametrize("prob", [float("nan"), -0.01, 1.01])
def test_invalid_probabilities_rejected(prob):
    value = bundle()
    value["y_prob"][0, 0] = prob
    with pytest.raises(ValueError, match="y_prob"):
        validate_prediction_bundle(value)


@pytest.mark.parametrize("mask_value", [0.5, float("nan")])
def test_nonbinary_or_nonfinite_label_mask_rejected(mask_value):
    value = bundle()
    value["label_mask"][0, 0] = mask_value
    with pytest.raises(ValueError, match="label_mask"):
        validate_prediction_bundle(value)


def test_all_unknown_targets_rejected():
    value = bundle()
    value["label_mask"].zero_()
    with pytest.raises(ValueError, match="no known targets"):
        validate_prediction_bundle(value)


@pytest.mark.parametrize("field", ["record_key", "record_id", "dataset_id"])
def test_identity_lengths_must_match_predictions(field):
    value = bundle()
    value[field] = value[field][:-1]
    with pytest.raises(ValueError, match=field):
        validate_prediction_bundle(value)


def test_duplicate_record_keys_rejected_by_default():
    value = bundle()
    value["record_key"] = ["PTB-XL/a", "PTB-XL/a"]
    with pytest.raises(ValueError, match="unique"):
        validate_prediction_bundle(value)


@pytest.mark.parametrize("lead_count", [12, 6, 4, 3, 2])
def test_all_project_lead_conditions_are_valid(lead_count):
    value = bundle()
    value["lead_count"] = lead_count
    validate_prediction_bundle(value)


@pytest.mark.parametrize("lead_count", [0, 1, 5, 7, 13, True])
def test_nonproject_lead_condition_rejected(lead_count):
    value = bundle()
    value["lead_count"] = lead_count
    with pytest.raises(ValueError, match="lead_count"):
        validate_prediction_bundle(value)


def test_threshold_fitting_is_validation_only():
    validate_threshold_fit_split(split="val")
    with pytest.raises(ValueError, match="development validation"):
        validate_threshold_fit_split(split="train")
    with pytest.raises(ValueError, match="development validation"):
        validate_threshold_fit_split(split="test")
    with pytest.raises(ValueError, match="development validation"):
        validate_threshold_fit_split(split="held_out")
