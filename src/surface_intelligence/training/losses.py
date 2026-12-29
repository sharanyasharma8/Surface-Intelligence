"""Segmentation losses."""

import torch
from torch.nn import functional as F


def soft_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    smooth: float = 1e-6,
) -> torch.Tensor:
    probabilities = torch.softmax(logits, dim=1)
    one_hot = F.one_hot(targets.clamp(0, num_classes - 1), num_classes=num_classes)
    one_hot = one_hot.permute(0, 3, 1, 2).to(probabilities.dtype)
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
) -> torch.Tensor:
    cross_entropy = F.cross_entropy(logits, targets)
    return cross_entropy + dice_weight * soft_dice_loss(logits, targets, num_classes)
