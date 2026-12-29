"""Training loop and checkpoint handling."""

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from surface_intelligence.evaluation.engine import evaluate_model
from surface_intelligence.models.segmentation import get_logits
from surface_intelligence.training.losses import segmentation_loss


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    config: dict,
    model_name: str,
    output_dir: str | Path,
    device: torch.device,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    settings = config["training"]
    num_classes = int(config["classes"]["count"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(settings["learning_rate"]),
        weight_decay=float(settings["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(settings["epochs"])
    )
    best_score = -1.0
    history = []

    for epoch in range(1, int(settings["epochs"]) + 1):
        model.train()
        losses = []
        for images, masks in train_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = get_logits(model, images)
            loss = segmentation_loss(
                logits, masks, num_classes, float(settings["dice_weight"])
            )
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()

        validation = evaluate_model(model, valid_loader, device, num_classes)
        train_loss = float(np.mean(losses)) if losses else 0.0
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation": validation,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(record)
        print(
            f"epoch {epoch:03d}/{settings['epochs']} "
            f"loss={train_loss:.4f} "
            f"val_foreground_iou={validation['foreground_macro_iou']:.4f}"
        )

        checkpoint = {
            "model_name": model_name,
            "model_state_dict": model.state_dict(),
            "config": config,
            "epoch": epoch,
            "validation_metrics": validation,
        }
        torch.save(checkpoint, output_dir / "last.pt")

        score = validation["foreground_macro_iou"]
        if score > best_score:
            best_score = score
            torch.save(checkpoint, output_dir / "best.pt")

        with (output_dir / "history.json").open("w", encoding="utf-8") as handle:
            json.dump(history, handle, indent=2)

    return {"best_validation_foreground_macro_iou": best_score, "epochs": len(history)}
