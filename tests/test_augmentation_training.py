"""Person E augmentation-training integration tests."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

import src.training.trainer as trainer_module
from scripts.train import _prepare_config
from src.training.losses import build_multilabel_loss
from src.training.seed import seed_everything
from src.training.trainer import Trainer, validate_augmentation_config


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(12, 2)

    def forward(self, x, time_mask=None):
        if time_mask is not None:
            x = x.masked_fill(~time_mask[:, None, :], 0)
        return self.fc(x.mean(dim=-1))


class TinyDataset(Dataset):
    def __init__(self):
        g = torch.Generator().manual_seed(123)
        self.x = torch.randn(12, 12, 32, generator=g)
        self.y = torch.randint(0, 2, (12, 2), generator=g).float()

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        return {
            "waveform": self.x[index].clone(),
            "labels": self.y[index].clone(),
            "time_mask": torch.ones(32, dtype=torch.bool),
            "label_mask": torch.ones(2),
            "record_key": f"D/r{index}",
            "record_id": f"r{index}",
            "dataset_id": "D",
        }


def metric(_y, p, _mask=None):
    return {"macro_auroc": float(p.mean())}


def make_trainer(seed=7, strategy="standard", augmentation=None, augmentation_seed=None,
                 lead_configurations=(12, 6, 4, 3, 2), lead_probabilities=None):
    seed_everything(seed)
    model = TinyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    return Trainer(
        model=model,
        optimizer=optimizer,
        criterion=build_multilabel_loss(),
        device="cpu",
        training_strategy=strategy,
        lead_configurations=lead_configurations,
        lead_probabilities=lead_probabilities,
        metric_fn=metric,
        lead_sampling_seed=seed + 11,
        augmentation_config=augmentation,
        augmentation_seed=augmentation_seed,
    )


def loaders(seed):
    train_generator = torch.Generator().manual_seed(seed + 31)
    train = DataLoader(TinyDataset(), batch_size=3, shuffle=True, generator=train_generator, num_workers=0)
    val = DataLoader(TinyDataset(), batch_size=4, shuffle=False, num_workers=0)
    return train, val


def assert_optimizer_equal(expected, actual):
    a, b = expected.state_dict(), actual.state_dict()
    assert a["param_groups"] == b["param_groups"]
    assert a["state"].keys() == b["state"].keys()
    for key in a["state"]:
        assert a["state"][key].keys() == b["state"][key].keys()
        for field, value in a["state"][key].items():
            other = b["state"][key][field]
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(other, value, rtol=0, atol=0)
            else:
                assert other == value


def assert_histories_equal(expected, actual):
    assert len(expected) == len(actual)
    for left, right in zip(expected, actual):
        for key in ("epoch", "validation_lead_counts", "monitor", "improved"):
            assert left[key] == right[key]
        assert right["train_loss"] == pytest.approx(left["train_loss"], rel=0, abs=0)
        assert right["monitor_value"] == pytest.approx(left["monitor_value"], rel=0, abs=0)
        for lead in left["validation"]:
            assert right["validation"][lead]["loss"] == pytest.approx(
                left["validation"][lead]["loss"], rel=0, abs=0
            )
            assert right["validation"][lead]["macro_auroc"] == pytest.approx(
                left["validation"][lead]["macro_auroc"], rel=0, abs=0
            )


def test_disabled_path_preserves_v1_trainer_state():
    trainer = make_trainer()
    state = trainer.state_dict()
    assert state["format_version"] == 1
    assert set(state) == {"format_version", "lead_generator_state"}
    trainer.load_state_dict(state)




@pytest.mark.parametrize("strategy", ["standard", "structured_lead_dropout"])
def test_disabled_training_input_matches_historical_mask_path_exactly(strategy):
    historical = make_trainer(strategy=strategy)
    integrated = make_trainer(strategy=strategy)
    x = torch.arange(4 * 12 * 16, dtype=torch.float32).reshape(4, 12, 16)
    tm = torch.ones(4, 16, dtype=torch.bool)

    expected = historical._training_mask(x)
    actual = integrated._training_input(x, tm)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        integrated.state_dict()["lead_generator_state"],
        historical.state_dict()["lead_generator_state"],
        rtol=0, atol=0,
    )


def test_augmentation_config_and_seed_validation():
    assert validate_augmentation_config(None, None) is None
    with pytest.raises(ValueError, match="requires augmentation_config"):
        validate_augmentation_config(None, 1)
    with pytest.raises(ValueError, match="nonempty"):
        validate_augmentation_config({}, 1)
    with pytest.raises(ValueError, match="explicit non-negative"):
        validate_augmentation_config({"gain": {}}, None)
    with pytest.raises(ValueError, match="explicit non-negative"):
        validate_augmentation_config({"gain": {}}, -1)
    with pytest.raises(ValueError, match="Unknown perturbation"):
        validate_augmentation_config({"not_a_perturbation": {}}, 1)


def test_augmentation_rng_is_independent_of_lead_and_global_rng():
    config = {"gain": {"min_gain": 0.9, "max_gain": 1.1}, "gaussian_noise": {"noise_std_mv": 0.02}}
    plain = make_trainer(strategy="structured_lead_dropout")
    augmented = make_trainer(strategy="structured_lead_dropout", augmentation=config, augmentation_seed=99)
    x = torch.ones(4, 12, 16)
    tm = torch.ones(4, 16, dtype=torch.bool)

    plain._training_mask(x)
    global_before = torch.get_rng_state().clone()
    augmented._training_input(x, tm)
    global_after = torch.get_rng_state().clone()

    torch.testing.assert_close(global_after, global_before, rtol=0, atol=0)
    torch.testing.assert_close(
        augmented.state_dict()["lead_generator_state"],
        plain.state_dict()["lead_generator_state"], rtol=0, atol=0
    )
    assert augmented.state_dict()["format_version"] == 2
    assert "augmentation_generator_state" in augmented.state_dict()


def test_training_integration_masks_before_augmentation_and_never_augments_eval(monkeypatch):
    trainer = make_trainer(
        strategy="structured_lead_dropout",
        augmentation={"gain": {}},
        augmentation_seed=5,
        lead_configurations=(2,),
        lead_probabilities=(1.0,),
    )
    calls = []

    def inspect(waveform, time_mask, lead_configuration, generator, config):
        calls.append((waveform.clone(), time_mask.clone(), lead_configuration.clone(), config))
        assert (waveform[:, 2:, :] == 0).all()
        assert generator is trainer._augmentation_generator
        return waveform

    monkeypatch.setattr(trainer_module, "apply_perturbations", inspect)
    batch = next(iter(DataLoader(TinyDataset(), batch_size=3, shuffle=False, num_workers=0)))
    trainer.train_epoch([batch])
    trainer.validate([batch], lead_count=2)
    trainer.predict([batch], lead_count=2)
    assert len(calls) == 1


def test_augmented_trainer_state_is_backward_safe():
    old = make_trainer().state_dict()
    augmented = make_trainer(augmentation={"gain": {}}, augmentation_seed=3)
    with pytest.raises(RuntimeError, match="requires trainer state format_version 2"):
        augmented.load_state_dict(old)

    augmented_state = augmented.state_dict()
    plain = make_trainer()
    with pytest.raises(RuntimeError, match="augmentation RNG but augmentation is disabled"):
        plain.load_state_dict(augmented_state)


@pytest.mark.parametrize("strategy", ["standard", "structured_lead_dropout"])
def test_augmented_uninterrupted_and_resumed_training_are_identical(tmp_path, strategy):
    seed = 20261119
    leads = (12, 6, 4, 3, 2)
    augmentation = {
        "gain": {"min_gain": 0.9, "max_gain": 1.1},
        "gaussian_noise": {"noise_std_mv": 0.02},
    }
    config = {"resume_contract": 2, "strategy": strategy, "augmentation": augmentation, "augmentation_seed": 901}
    metadata = {"architecture": "tiny", "training_strategy": strategy, "augmentation": {"seed": 901}}

    full = make_trainer(seed, strategy, augmentation, 901)
    full_train, full_val = loaders(seed)
    full_history = full.fit_lead_conditions(
        full_train, full_val, epochs=4, validation_lead_counts=leads,
        monitor="macro_auroc", aggregate_monitor_name="mean_macro_auroc_5lead",
        monitor_mode="max", patience=None,
        checkpoint_path=tmp_path / f"{strategy}-full-best.pt",
        latest_checkpoint_path=tmp_path / f"{strategy}-full-latest.pt",
        checkpoint_config=config, checkpoint_metadata=metadata,
        restore_best_at_end=False,
    )

    first = make_trainer(seed, strategy, augmentation, 901)
    first_train, first_val = loaders(seed)
    split_best = tmp_path / f"{strategy}-split-best.pt"
    split_latest = tmp_path / f"{strategy}-split-latest.pt"
    first.fit_lead_conditions(
        first_train, first_val, epochs=2, validation_lead_counts=leads,
        monitor="macro_auroc", aggregate_monitor_name="mean_macro_auroc_5lead",
        monitor_mode="max", patience=None,
        checkpoint_path=split_best, latest_checkpoint_path=split_latest,
        checkpoint_config=config, checkpoint_metadata=metadata,
        restore_best_at_end=False,
    )

    payload = torch.load(split_latest, map_location="cpu", weights_only=False)
    assert payload["format_version"] == 1
    assert payload["trainer_state"]["format_version"] == 2
    assert "augmentation_generator_state" in payload["trainer_state"]

    resumed = make_trainer(seed, strategy, augmentation, 901)
    resumed_train, resumed_val = loaders(seed)
    resumed_history = resumed.fit_lead_conditions(
        resumed_train, resumed_val, epochs=4, validation_lead_counts=leads,
        monitor="macro_auroc", aggregate_monitor_name="mean_macro_auroc_5lead",
        monitor_mode="max", patience=None,
        checkpoint_path=split_best, latest_checkpoint_path=split_latest,
        resume_checkpoint_path=split_latest,
        checkpoint_config=config, checkpoint_metadata=metadata,
        restore_best_at_end=False,
    )

    assert_histories_equal(full_history, resumed_history)
    for name, value in full.model.state_dict().items():
        torch.testing.assert_close(resumed.model.state_dict()[name], value, rtol=0, atol=0)
    assert_optimizer_equal(full.optimizer, resumed.optimizer)
    full_state, resumed_state = full.state_dict(), resumed.state_dict()
    torch.testing.assert_close(resumed_state["lead_generator_state"], full_state["lead_generator_state"], rtol=0, atol=0)
    torch.testing.assert_close(resumed_state["augmentation_generator_state"], full_state["augmentation_generator_state"], rtol=0, atol=0)
    torch.testing.assert_close(resumed_train.generator.get_state(), full_train.generator.get_state(), rtol=0, atol=0)


def args(**overrides):
    values = dict(
        default_config="configs/default.yaml",
        architecture_config="configs/rescnn.yaml",
        strategy="standard", holdout="Ningbo", mode="production",
        learning_rate=None, production_hparams="configs/production_hparams.json",
        smoke=True, augmentation_config=None, augmentation_seed=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_runner_keeps_no_augmentation_config_unchanged_and_serializes_enabled_mode():
    plain, plain_lr = _prepare_config(args())
    assert "augmentation" not in plain
    assert plain_lr == pytest.approx(0.001)

    augmented, augmented_lr = _prepare_config(args(
        augmentation_config="configs/augmentation_mild.yaml",
        augmentation_seed=2026,
    ))
    assert augmented_lr == pytest.approx(plain_lr)
    info = augmented["augmentation"]
    assert info["version"] == 1
    assert info["name"] == "mild_v1"
    assert info["seed"] == 2026
    assert len(info["config_sha256"]) == 64
    assert set(info["perturbations"]) == {
        "time_shift", "gain", "baseline_wander", "gaussian_noise", "lead_corruption"
    }


def test_runner_forbids_augmentation_pilot_or_implicit_seed():
    with pytest.raises(ValueError, match="pilot mode is not permitted"):
        _prepare_config(args(mode="pilot", learning_rate=0.001,
                             augmentation_config="configs/augmentation_mild.yaml",
                             augmentation_seed=2026))
    with pytest.raises(ValueError, match="augmentation-seed is required"):
        _prepare_config(args(augmentation_config="configs/augmentation_mild.yaml"))
    with pytest.raises(ValueError, match="requires --augmentation-config"):
        _prepare_config(args(augmentation_seed=2026))
