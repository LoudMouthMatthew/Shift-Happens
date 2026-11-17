"""Artifact-state regression: failed production evaluation must never look complete."""
import json

import pandas as pd
import pytest
import torch

from src.training.config import load_merged_config


def test_production_evaluation_failure_leaves_incomplete_marker(monkeypatch, tmp_path):
    import scripts.train as train

    config = load_merged_config("configs/default.yaml", "configs/rescnn.yaml")
    config["training_strategy"] = "standard"
    config["holdout_dataset"] = "Ningbo"
    config["smoke"] = True
    config["training"]["learning_rate"] = 3e-4
    config["training"]["epochs"] = 1

    monkeypatch.setattr(train, "_prepare_config", lambda args: (config, 3e-4))
    monkeypatch.setattr(train, "_git_commit", lambda: "c" * 40)
    monkeypatch.setattr(train, "sha256_file", lambda path: "1" * 64)
    monkeypatch.setattr(train, "label_columns", lambda: ["y0", "y1", "y2", "y3"])
    monkeypatch.setattr(train, "mask_columns", lambda: [])

    def fake_load_split(_holdout, split, smoke=False):
        dataset = "Ningbo" if split == "test" else "PTB-XL"
        return pd.DataFrame(
            {
                "dataset": [dataset],
                "record_id": ["r1"],
                "record_key": [f"{dataset}/r1"],
            }
        )

    monkeypatch.setattr(train, "load_split", fake_load_split)
    monkeypatch.setattr(train, "_make_loader", lambda *args, **kwargs: ["loader"])

    class FakeModel:
        def to(self, _device):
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
            checkpoint = kwargs["checkpoint_path"]
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.write_bytes(b"checkpoint")
            return [
                {
                    "epoch": 1,
                    "train_loss": 1.0,
                    "validation_lead_counts": [12, 6, 4, 3, 2],
                    "validation": {},
                    "monitor": "mean_macro_auroc_5lead",
                    "monitor_value": 0.5,
                    "improved": True,
                }
            ]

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
            "training_strategy": "standard",
            "held_out_dataset": "Ningbo",
            "seed": 42,
            "smoke": True,
            "checkpoint_sha256": "2" * 64,
            "config_sha256": "3" * 64,
            "config_text": json.dumps({}),
        },
    )

    def fake_save(path, prediction, *, split, experiment):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"prediction")

    monkeypatch.setattr(train, "save_predictions", fake_save)

    def fail_evaluation(*args, **kwargs):
        raise RuntimeError("synthetic evaluation failure")

    monkeypatch.setattr(train, "evaluate_files", fail_evaluation)

    output = tmp_path / "production"
    monkeypatch.setattr(
        "sys.argv",
        [
            "train.py",
            "--architecture-config",
            "configs/rescnn.yaml",
            "--strategy",
            "standard",
            "--holdout",
            "Ningbo",
            "--mode",
            "production",
            "--data-root",
            str(tmp_path),
            "--output-dir",
            str(output),
            "--smoke",
        ],
    )

    with pytest.raises(RuntimeError, match="synthetic evaluation failure"):
        train.main()

    assert (output / "INCOMPLETE").is_file()
    assert not (output / "run_summary.json").exists()
