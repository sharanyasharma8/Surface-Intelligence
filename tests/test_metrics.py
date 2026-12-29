import torch

from surface_intelligence.evaluation.metrics import (
    metrics_from_confusion_matrix,
    update_confusion_matrix,
)


def test_confusion_matrix_and_metrics():
    targets = torch.tensor([[0, 1], [2, 2]])
    predictions = torch.tensor([[0, 1], [1, 2]])
    matrix = torch.zeros((3, 3), dtype=torch.int64)
    matrix = update_confusion_matrix(matrix, targets, predictions, 3)

    assert matrix.tolist() == [[1, 0, 0], [0, 1, 0], [0, 1, 1]]
    metrics = metrics_from_confusion_matrix(matrix, ("background", "wall", "floor"))
    assert metrics["per_class"]["wall"]["iou"] == 0.5
    assert metrics["per_class"]["floor"]["recall"] == 0.5
    assert 0.0 <= metrics["foreground_macro_iou"] <= 1.0
