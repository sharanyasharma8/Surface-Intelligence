"""Confusion-matrix-based segmentation metrics."""

import numpy as np
import torch


def update_confusion_matrix(
    matrix: torch.Tensor,
    targets: torch.Tensor,
    predictions: torch.Tensor,
    num_classes: int,
    ignore_index: int | None = None,
) -> torch.Tensor:
    targets = targets.reshape(-1).long()
    predictions = predictions.reshape(-1).long()
    valid = (targets >= 0) & (targets < num_classes)
    if ignore_index is not None:
        valid &= targets != ignore_index
    encoded = num_classes * targets[valid] + predictions[valid]
    counts = torch.bincount(encoded, minlength=num_classes**2)
    return matrix + counts.reshape(num_classes, num_classes).to(matrix.device)


def metrics_from_confusion_matrix(
    matrix: torch.Tensor | np.ndarray,
    class_names: tuple[str, ...] | list[str] | None = None,
) -> dict:
    values = matrix.detach().cpu().numpy() if isinstance(matrix, torch.Tensor) else np.asarray(matrix)
    values = values.astype(np.float64)
    true_positive = np.diag(values)
    actual = values.sum(axis=1)
    predicted = values.sum(axis=0)
    union = actual + predicted - true_positive

    iou = np.divide(true_positive, union, out=np.zeros_like(true_positive), where=union > 0)
    dice_denominator = actual + predicted
    dice = np.divide(
        2 * true_positive, dice_denominator,
        out=np.zeros_like(true_positive), where=dice_denominator > 0
    )
    precision = np.divide(
        true_positive, predicted, out=np.zeros_like(true_positive), where=predicted > 0
    )
    recall = np.divide(
        true_positive, actual, out=np.zeros_like(true_positive), where=actual > 0
    )

    names = class_names or tuple(f"class_{index}" for index in range(len(true_positive)))
    per_class = {}
    for index, name in enumerate(names):
        per_class[name] = {
            "iou": float(iou[index]),
            "dice": float(dice[index]),
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "support": int(actual[index]),
        }

    foreground = slice(1, None) if len(names) > 1 else slice(None)
    return {
        "per_class": per_class,
        "macro_iou": float(iou.mean()),
        "macro_dice": float(dice.mean()),
        "foreground_macro_iou": float(iou[foreground].mean()),
        "foreground_macro_dice": float(dice[foreground].mean()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "pixel_accuracy": float(true_positive.sum() / max(values.sum(), 1.0)),
        "confusion_matrix": values.astype(np.int64).tolist(),
    }
