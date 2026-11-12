import json
from types import SimpleNamespace

import pytest
import pandas as pd
import torch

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


def test_pilot_main_never_loads_test_rows(monkeypatch, tmp_path):
    import scripts.train as train

    events = []
    config = merged("residual_cnn")
    config["training_strategy"] = "standard"
    config["holdout_dataset"] = "Ningbo"
    config["smoke"] = True
    config["training"]["learning_rate"] = 1e-3
    config["training"]["epochs"] = 1

    monkeypatch.setattr(train, "_prepare_config", lambda args: (config, 1e-3))
    monkeypatch.setattr(train, "_git_commit", lambda: "a" * 40)
    monkeypatch.setattr(train, "sha256_file", lambda path: "0" * 64)
    monkeypatch.setattr(train, "label_columns", lambda: ["y0", "y1", "y2", "y3"])
    monkeypatch.setattr(train, "mask_columns", lambda: [])

    def fake_load_split(holdout, split, smoke=False):
        events.append(f"load_{split}")
        assert holdout == "Ningbo"
        return pd.DataFrame({
            "dataset": ["PTB-XL"],
            "record_id": ["r1"],
            "record_key": ["PTB-XL/r1"],
        })

    monkeypatch.setattr(train, "load_split", fake_load_split)
    monkeypatch.setattr(train, "_make_loader", lambda *args, **kwargs: ["loader"])

    class FakeModel:
        def to(self, device):
            return self
        def parameters(self):
            return [torch.nn.Parameter(torch.zeros(1))]

    monkeypatch.setattr(train, "_build_model", lambda config, num_classes: FakeModel())
    monkeypatch.setattr(train, "AdamW", lambda *args, **kwargs: object())
    monkeypatch.setattr(train, "build_multilabel_loss", lambda device=None: object())

    class FakeTrainer:
        def __init__(self, **kwargs):
            pass
        def fit_lead_conditions(self, *args, **kwargs):
            events.append("fit")
            checkpoint = kwargs["checkpoint_path"]
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.write_bytes(b"checkpoint")
            return [{
                "epoch": 1,
                "train_loss": 1.0,
                "validation_lead_counts": [12, 6, 4, 3, 2],
                "validation": {},
                "monitor": "mean_macro_auroc_5lead",
                "monitor_value": 0.5,
                "improved": True,
            }]
        def validate_lead_conditions(self, loader, lead_counts):
            return {
                lead: {"loss": 1.0, "macro_auroc": 0.5}
                for lead in lead_counts
            }

    monkeypatch.setattr(train, "Trainer", FakeTrainer)
    out = tmp_path / "pilot"
    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--architecture-config", "configs/rescnn.yaml",
            "--strategy", "standard",
            "--holdout", "Ningbo",
            "--mode", "pilot",
            "--learning-rate", "0.001",
            "--data-root", str(tmp_path),
            "--output-dir", str(out),
            "--smoke",
        ],
    )

    train.main()

    assert events == ["load_train", "load_val", "fit"]
    assert (out / "pilot_summary.json").is_file()
    assert not (out / "INCOMPLETE").exists()


def test_production_loads_test_only_after_checkpoint_selection(monkeypatch, tmp_path):
    import scripts.train as train

    events = []
    config = merged("residual_cnn")
    config["training_strategy"] = "structured_lead_dropout"
    config["holdout_dataset"] = "Ningbo"
    config["smoke"] = True
    config["training"]["learning_rate"] = 3e-4
    config["training"]["epochs"] = 1

    monkeypatch.setattr(train, "_prepare_config", lambda args: (config, 3e-4))
    monkeypatch.setattr(train, "_git_commit", lambda: "b" * 40)
    monkeypatch.setattr(train, "sha256_file", lambda path: "1" * 64)
    monkeypatch.setattr(train, "label_columns", lambda: ["y0", "y1", "y2", "y3"])
    monkeypatch.setattr(train, "mask_columns", lambda: [])

    def fake_load_split(holdout, split, smoke=False):
        events.append(f"load_{split}")
        if split == "test":
            assert "fit" in events
            dataset = "Ningbo"
        else:
            dataset = "PTB-XL"
        return pd.DataFrame({
            "dataset": [dataset],
            "record_id": ["r1"],
            "record_key": [f"{dataset}/r1"],
        })

    monkeypatch.setattr(train, "load_split", fake_load_split)
    monkeypatch.setattr(train, "_make_loader", lambda *args, **kwargs: ["loader"])

    class FakeModel:
        def to(self, device):
            return self
        def parameters(self):
            return [torch.nn.Parameter(torch.zeros(1))]

    monkeypatch.setattr(train, "_build_model", lambda config, num_classes: FakeModel())
    monkeypatch.setattr(train, "AdamW", lambda *args, **kwargs: object())
    monkeypatch.setattr(train, "build_multilabel_loss", lambda device=None: object())

    class FakeTrainer:
        def __init__(self, **kwargs):
            pass
        def fit_lead_conditions(self, *args, **kwargs):
            events.append("fit")
            checkpoint = kwargs["checkpoint_path"]
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.write_bytes(b"checkpoint")
            return [{
                "epoch": 1,
                "train_loss": 1.0,
                "validation_lead_counts": [12, 6, 4, 3, 2],
                "validation": {},
                "monitor": "mean_macro_auroc_5lead",
                "monitor_value": 0.5,
                "improved": True,
            }]
        def validate_lead_conditions(self, loader, lead_counts):
            return {
                lead: {"loss": 1.0, "macro_auroc": 0.5}
                for lead in lead_counts
            }
        def predict(self, loader, *, lead_count):
            return {"lead_count": lead_count}

    monkeypatch.setattr(train, "Trainer", FakeTrainer)
    monkeypatch.setattr(
        train,
        "experiment_metadata",
        lambda **kwargs: {
            "architecture": "rescnn",
            "training_strategy": "structured_lead_dropout",
            "held_out_dataset": "Ningbo",
            "seed": 42,
            "smoke": True,
            "checkpoint_sha256": "2" * 64,
            "config_sha256": "3" * 64,
            "config_text": "{}",
        },
    )

    def fake_save(path, prediction, *, split, experiment):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"prediction")

    monkeypatch.setattr(train, "save_predictions", fake_save)
    monkeypatch.setattr(train, "evaluate_files", lambda paths, output, threshold_policy: [])
    monkeypatch.setattr(train, "plot_results", lambda *args, **kwargs: None)

    out = tmp_path / "production"
    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--architecture-config", "configs/rescnn.yaml",
            "--strategy", "structured_lead_dropout",
            "--holdout", "Ningbo",
            "--mode", "production",
            "--data-root", str(tmp_path),
            "--output-dir", str(out),
            "--smoke",
        ],
    )

    train.main()

    assert events[:3] == ["load_train", "load_val", "fit"]
    assert events[3] == "load_test"
    assert (out / "run_summary.json").is_file()
    assert not (out / "INCOMPLETE").exists()
