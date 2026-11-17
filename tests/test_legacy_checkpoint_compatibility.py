"""Protect readability of checkpoints created by the core production code."""
import torch
from torch import nn

from src.training.checkpointing import load_checkpoint


def test_load_checkpoint_accepts_core_v1_payload(tmp_path):
    torch.manual_seed(11)
    model = nn.Linear(3, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    x = torch.randn(5, 3)
    loss = model(x).square().mean()
    loss.backward()
    optimizer.step()

    legacy_payload = {
        "format_version": 1,
        "epoch": 7,
        "best_metric": 0.8123,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": None,
        "config": {"legacy": True},
        "metadata": {"architecture": "test", "mode": "production"},
        "trainer_state": {},
    }
    path = tmp_path / "legacy-v1.pt"
    torch.save(legacy_payload, path)

    restored = nn.Linear(3, 2)
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=1e-3)
    loaded = load_checkpoint(
        path,
        model=restored,
        optimizer=restored_optimizer,
        map_location="cpu",
    )

    assert loaded["format_version"] == 1
    assert loaded["epoch"] == 7
    assert loaded["best_metric"] == 0.8123
    assert loaded["config"] == {"legacy": True}
    for expected, actual in zip(model.parameters(), restored.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    expected_state = optimizer.state_dict()
    actual_state = restored_optimizer.state_dict()
    assert expected_state["param_groups"] == actual_state["param_groups"]
    assert expected_state["state"].keys() == actual_state["state"].keys()
    for key in expected_state["state"]:
        for field, value in expected_state["state"][key].items():
            other = actual_state["state"][key][field]
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(other, value, rtol=0, atol=0)
            else:
                assert other == value
