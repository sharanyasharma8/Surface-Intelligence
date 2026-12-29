"""Model evaluation loops."""

import torch
from torch.utils.data import DataLoader

from surface_intelligence.evaluation.metrics import (
    metrics_from_confusion_matrix,
    update_confusion_matrix,
)
from surface_intelligence.models.segmentation import get_logits


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int = 3,
) -> dict:
    model.eval()
    matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        predictions = get_logits(model, images).argmax(dim=1)
        matrix = update_confusion_matrix(
            matrix, masks, predictions, num_classes, ignore_index=255
        )

    return metrics_from_confusion_matrix(matrix, ("background", "wall", "floor"))
