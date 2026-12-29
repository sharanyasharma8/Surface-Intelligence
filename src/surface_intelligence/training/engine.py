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


def save_checkpoint(checkpoint: dict, path: Path) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def train_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    config: dict,
    model_name: str,
    output_dir: str | Path,
    device: torch.device,
    resume: bool = False,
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
    start_epoch = 1
    last_path = output_dir / "last.pt"

    if resume and last_path.is_file():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        if checkpoint.get("model_name") != model_name:
            raise ValueError("Resume checkpoint belongs to a different model")
        required = (
            "optimizer_state_dict",
            "scheduler_state_dict",
            "history",
            "python_rng_state",
            "numpy_rng_state",
            "torch_rng_state",
            "train_loader_generator_state",
        )
        if any(key not in checkpoint for key in required):
            raise ValueError(
                "Resume checkpoint does not contain training state; "
                "start this experiment with a fresh output directory"
            )
        saved_settings = checkpoint["config"]["training"]
        for key in (
            "epochs",
            "image_size",
            "batch_size",
            "learning_rate",
            "weight_decay",
            "dice_weight",
            "device",
        ):
            if saved_settings.get(key) != settings.get(key):
                raise ValueError(f"Cannot resume after changing training setting: {key}")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        history = checkpoint["history"]
        best_score = float(checkpoint["best_validation_foreground_macro_iou"])
        start_epoch = int(checkpoint["epoch"]) + 1
        random.setstate(checkpoint["python_rng_state"])
        np.random.set_state(checkpoint["numpy_rng_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if checkpoint["cuda_rng_state"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(checkpoint["cuda_rng_state"], device)
        if checkpoint["train_loader_generator_state"] is not None:
            if train_loader.generator is None:
                raise ValueError("Resume requires the original training DataLoader generator")
            train_loader.generator.set_state(checkpoint["train_loader_generator_state"])
        print(f"Resuming {model_name} from epoch {start_epoch}")

    for epoch in range(start_epoch, int(settings["epochs"]) + 1):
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
        score = validation["foreground_macro_iou"]
        if score > best_score:
            best_score = score
            save_checkpoint(checkpoint, output_dir / "best.pt")

        last_checkpoint = {
            **checkpoint,
            "best_validation_foreground_macro_iou": best_score,
            "history": history,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state(device) if device.type == "cuda" else None
            ),
            "train_loader_generator_state": (
                train_loader.generator.get_state()
                if train_loader.generator is not None else None
            ),
        }
        save_checkpoint(last_checkpoint, last_path)

        with (output_dir / "history.json").open("w", encoding="utf-8") as handle:
            json.dump(history, handle, indent=2)

    return {
        "best_validation_foreground_macro_iou": best_score,
        "epochs": len(history),
        "resumed_from_epoch": start_epoch - 1,
    }
