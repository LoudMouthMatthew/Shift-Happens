import json
from types import SimpleNamespace

import pytest

from scripts.train import (
    PILOT_LEARNING_RATES,
    _build_model,
    _load_production_learning_rate,
    _resolve_learning_rate,
    _validate_frozen_methodology,
)
from src.training.config import load_merged_config


def merged(architecture):
    path = "configs/rescnn.yaml" if architecture == "residual_cnn" else "configs/transformer.yaml"
    return load_merged_config("configs/default.yaml", path)


@pytest.mark.parametrize("architecture", ["residual_cnn", "waveform_transformer"])
def test_frozen_methodology_config_and_model_build(architecture):
    config = merged(architecture)
    _validate_frozen_methodology(config)
    model = _build_model(config, 4)
    assert model.num_classes == 4


@pytest.mark.parametrize(
    "architecture,learning_rate",
    [
        ("residual_cnn", 1e-3),
        ("residual_cnn", 3e-4),
        ("waveform_transformer", 3e-4),
        ("waveform_transformer", 1e-4),
    ],
)
def test_pilot_learning_rate_gate_accepts_only_predeclared_candidates(
    architecture, learning_rate
):
    config = merged(architecture)
    args = SimpleNamespace(
        mode="pilot",
        strategy="standard",
        learning_rate=learning_rate,
        production_hparams="unused.json",
        holdout="Ningbo",
    )
    assert _resolve_learning_rate(args, config) == learning_rate
    assert learning_rate in PILOT_LEARNING_RATES[architecture]


def test_pilot_rejects_structured_training_and_unplanned_rate():
    config = merged("residual_cnn")
    structured = SimpleNamespace(
        mode="pilot",
        strategy="structured_lead_dropout",
        learning_rate=1e-3,
        production_hparams="unused.json",
        holdout="Ningbo",
    )
    with pytest.raises(ValueError, match="standard training only"):
        _resolve_learning_rate(structured, config)

    unplanned = SimpleNamespace(
        mode="pilot",
        strategy="standard",
        learning_rate=5e-4,
        production_hparams="unused.json",
        holdout="Ningbo",
    )
    with pytest.raises(ValueError, match="must be one of"):
        _resolve_learning_rate(unplanned, config)


def test_production_hparams_gate_requires_frozen_file(tmp_path):
    path = tmp_path / "hparams.json"
    path.write_text(json.dumps({"version": 1, "status": "unfrozen", "learning_rates": {}}))
    with pytest.raises(RuntimeError, match="not frozen"):
        _load_production_learning_rate(
            path, architecture="residual_cnn", holdout="Ningbo"
        )

    path.write_text(json.dumps({
        "version": 1,
        "status": "frozen",
        "learning_rates": {"residual_cnn": {"Ningbo": 3e-4}},
    }))
    assert _load_production_learning_rate(
        path, architecture="residual_cnn", holdout="Ningbo"
    ) == pytest.approx(3e-4)


def test_production_rejects_cli_learning_rate_override():
    config = merged("waveform_transformer")
    args = SimpleNamespace(
        mode="production",
        strategy="standard",
        learning_rate=3e-4,
        production_hparams="configs/production_hparams.json",
        holdout="Ningbo",
    )
    with pytest.raises(ValueError, match="comes only from the frozen hparams file"):
        _resolve_learning_rate(args, config)
