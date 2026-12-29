"""Segmentation losses with support for ignored pixels."""

import torch
from torch.nn import functional as F


def soft_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    smooth: float = 1e-6,
    ignore_index: int = 255,
) -> torch.Tensor:
    probabilities = torch.softmax(logits, dim=1)
    valid = targets != ignore_index
    safe_targets = targets.masked_fill(~valid, 0)
    one_hot = F.one_hot(safe_targets.clamp(0, num_classes - 1), num_classes=num_classes)
    one_hot = one_hot.permute(0, 3, 1, 2).to(probabilities.dtype)
    valid_mask = valid.unsqueeze(1).to(probabilities.dtype)
    probabilities = probabilities * valid_mask
    one_hot = one_hot * valid_mask

    dimensions = (0, 2, 3)
    intersection = torch.sum(probabilities * one_hot, dim=dimensions)
    denominator = torch.sum(probabilities + one_hot, dim=dimensions)
    dice = (2.0 * intersection + smooth) / (denominator + smooth)
    return 1.0 - dice.mean()


def segmentation_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    dice_weight: float = 0.5,
    ignore_index: int = 255,
) -> torch.Tensor:
    valid = targets != ignore_index
    cross_entropy_map = F.cross_entropy(
        logits, targets, ignore_index=ignore_index, reduction="none"
    )
    if valid.any():
        cross_entropy = cross_entropy_map[valid].mean()
    else:
        cross_entropy = logits.sum() * 0.0

    dice = soft_dice_loss(
        logits, targets, num_classes, ignore_index=ignore_index
    )
    return cross_entropy + dice_weight * dice
