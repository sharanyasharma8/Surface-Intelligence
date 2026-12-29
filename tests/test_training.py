import json

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from surface_intelligence.training import engine
from surface_intelligence.training.losses import segmentation_loss


def test_training_writes_best_checkpoint_and_history(tmp_path):
    torch.manual_seed(4)
    images = torch.randn(4, 3, 16, 16)
    masks = torch.randint(0, 3, (4, 16, 16))
    loader = DataLoader(TensorDataset(images, masks), batch_size=2)
    model = nn.Conv2d(3, 3, kernel_size=1)

    config = {
        "training": {
            "epochs": 1,
            "learning_rate": 0.001,
            "weight_decay": 0.0,
            "dice_weight": 0.5,
        },
        "classes": {"count": 3},
    }
    summary = engine.train_model(
        model, loader, loader, config, "test_model", tmp_path, torch.device("cpu")
    )

    assert summary["epochs"] == 1
    assert (tmp_path / "best.pt").is_file()
    assert (tmp_path / "last.pt").is_file()
    history = json.loads((tmp_path / "history.json").read_text())
    assert len(history) == 1


def test_training_resumes_after_an_interrupted_epoch(tmp_path, monkeypatch):
    torch.manual_seed(7)
    images = torch.randn(4, 3, 16, 16)
    masks = torch.randint(0, 3, (4, 16, 16))
    loader = DataLoader(TensorDataset(images, masks), batch_size=2)
    config = {
        "training": {
            "epochs": 2,
            "learning_rate": 0.001,
            "weight_decay": 0.0,
            "dice_weight": 0.5,
        },
        "classes": {"count": 3},
    }
    model = nn.Conv2d(3, 3, kernel_size=1)
    original_evaluate = engine.evaluate_model
    calls = 0

    def interrupt_after_first_epoch(model, loader, device, num_classes):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated session interruption")
        return original_evaluate(model, loader, device, num_classes)

    monkeypatch.setattr(engine, "evaluate_model", interrupt_after_first_epoch)
    with pytest.raises(RuntimeError, match="simulated session interruption"):
        engine.train_model(
            model, loader, loader, config, "test_model", tmp_path, torch.device("cpu")
        )

    checkpoint = torch.load(tmp_path / "last.pt", map_location="cpu", weights_only=False)
    assert checkpoint["epoch"] == 1
    assert len(checkpoint["history"]) == 1

    monkeypatch.setattr(engine, "evaluate_model", original_evaluate)
    resumed_model = nn.Conv2d(3, 3, kernel_size=1)
    summary = engine.train_model(
        resumed_model,
        loader,
        loader,
        config,
        "test_model",
        tmp_path,
        torch.device("cpu"),
        resume=True,
    )

    assert summary["epochs"] == 2
    history = json.loads((tmp_path / "history.json").read_text())
    assert [record["epoch"] for record in history] == [1, 2]


def test_segmentation_loss_ignores_void_pixels():
    logits = torch.randn(1, 3, 8, 8, requires_grad=True)
    targets = torch.full((1, 8, 8), 255, dtype=torch.long)

    loss = segmentation_loss(logits, targets, num_classes=3)
    loss.backward()

    assert torch.isfinite(loss)
    assert loss.item() == 0.0
    assert torch.count_nonzero(logits.grad) == 0
