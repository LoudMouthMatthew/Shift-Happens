"""End-to-end CPU regression for epoch-boundary Colab resume semantics."""
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.training.losses import build_multilabel_loss
from src.training.seed import seed_everything
from src.training.trainer import Trainer


class TinyDataset(Dataset):
    def __init__(self):
        g = torch.Generator().manual_seed(1234)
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
        }


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(12, 2)

    def forward(self, x, time_mask=None):
        if time_mask is not None:
            x = x.masked_fill(~time_mask[:, None, :], 0)
        return self.fc(x.mean(dim=-1))


def _metric(_y_true, y_prob, _label_mask=None):
    # A deterministic scalar is sufficient to exercise checkpoint selection;
    # the scientific AUROC implementation is covered by the evaluation tests.
    return {"macro_auroc": float(y_prob.mean())}


def _make(seed, strategy):
    seed_everything(seed)
    model = TinyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=build_multilabel_loss(),
        device="cpu",
        training_strategy=strategy,
        metric_fn=_metric,
        lead_sampling_seed=seed + 17,
    )
    train_generator = torch.Generator().manual_seed(seed + 31)
    train_loader = DataLoader(
        TinyDataset(),
        batch_size=3,
        shuffle=True,
        generator=train_generator,
        num_workers=0,
    )
    validation_loader = DataLoader(
        TinyDataset(),
        batch_size=4,
        shuffle=False,
        num_workers=0,
    )
    return trainer, train_loader, validation_loader


def _assert_optimizer_equal(expected, actual):
    e = expected.state_dict()
    a = actual.state_dict()
    assert e["param_groups"] == a["param_groups"]
    assert e["state"].keys() == a["state"].keys()
    for key in e["state"]:
        assert e["state"][key].keys() == a["state"][key].keys()
        for field, value in e["state"][key].items():
            other = a["state"][key][field]
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(other, value, rtol=0, atol=0)
            else:
                assert other == value


def _assert_histories_equal(expected, actual):
    assert len(expected) == len(actual)
    for left, right in zip(expected, actual):
        assert left["epoch"] == right["epoch"]
        assert left["validation_lead_counts"] == right["validation_lead_counts"]
        assert left["monitor"] == right["monitor"]
        assert left["improved"] == right["improved"]
        assert right["train_loss"] == pytest.approx(left["train_loss"], rel=0, abs=0)
        assert right["monitor_value"] == pytest.approx(left["monitor_value"], rel=0, abs=0)
        assert right["validation"].keys() == left["validation"].keys()
        for lead in left["validation"]:
            assert right["validation"][lead]["loss"] == pytest.approx(
                left["validation"][lead]["loss"], rel=0, abs=0
            )
            assert right["validation"][lead]["macro_auroc"] == pytest.approx(
                left["validation"][lead]["macro_auroc"], rel=0, abs=0
            )


@pytest.mark.parametrize("strategy", ["standard", "structured_lead_dropout"])
def test_uninterrupted_and_resumed_training_are_identical(tmp_path, strategy):
    seed = 20261116
    leads = (12, 6, 4, 3, 2)
    config = {"resume_contract": 1, "strategy": strategy}
    metadata = {"architecture": "tiny", "training_strategy": strategy}

    full, full_train, full_val = _make(seed, strategy)
    full_history = full.fit_lead_conditions(
        full_train,
        full_val,
        epochs=4,
        validation_lead_counts=leads,
        monitor="macro_auroc",
        aggregate_monitor_name="mean_macro_auroc_5lead",
        monitor_mode="max",
        patience=None,
        checkpoint_path=tmp_path / f"{strategy}-full-best.pt",
        latest_checkpoint_path=tmp_path / f"{strategy}-full-latest.pt",
        checkpoint_config=config,
        checkpoint_metadata=metadata,
        restore_best_at_end=False,
    )

    first, first_train, first_val = _make(seed, strategy)
    split_best = tmp_path / f"{strategy}-split-best.pt"
    split_latest = tmp_path / f"{strategy}-split-latest.pt"
    first.fit_lead_conditions(
        first_train,
        first_val,
        epochs=2,
        validation_lead_counts=leads,
        monitor="macro_auroc",
        aggregate_monitor_name="mean_macro_auroc_5lead",
        monitor_mode="max",
        patience=None,
        checkpoint_path=split_best,
        latest_checkpoint_path=split_latest,
        checkpoint_config=config,
        checkpoint_metadata=metadata,
        restore_best_at_end=False,
    )

    resumed, resumed_train, resumed_val = _make(seed, strategy)
    resumed_history = resumed.fit_lead_conditions(
        resumed_train,
        resumed_val,
        epochs=4,
        validation_lead_counts=leads,
        monitor="macro_auroc",
        aggregate_monitor_name="mean_macro_auroc_5lead",
        monitor_mode="max",
        patience=None,
        checkpoint_path=split_best,
        latest_checkpoint_path=split_latest,
        resume_checkpoint_path=split_latest,
        checkpoint_config=config,
        checkpoint_metadata=metadata,
        restore_best_at_end=False,
    )

    _assert_histories_equal(full_history, resumed_history)
    for name, value in full.model.state_dict().items():
        torch.testing.assert_close(
            resumed.model.state_dict()[name], value, rtol=0, atol=0
        )
    _assert_optimizer_equal(full.optimizer, resumed.optimizer)
    torch.testing.assert_close(
        resumed.state_dict()["lead_generator_state"],
        full.state_dict()["lead_generator_state"],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        resumed_train.generator.get_state(),
        full_train.generator.get_state(),
        rtol=0,
        atol=0,
    )
