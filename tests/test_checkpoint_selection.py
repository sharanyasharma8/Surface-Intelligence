import json

from surface_intelligence.evaluation.checkpoint_selection import select_checkpoint


def test_selector_uses_validation_metric_not_held_out_metric(tmp_path):
    results = tmp_path / "results"
    matrix = results / "experiment-matrix"
    matrix.mkdir(parents=True)
    first = results / "unet-baseline" / "best.pt"
    second = results / "deeplabv3-robust" / "best.pt"
    first.parent.mkdir(parents=True)
    second.parent.mkdir(parents=True)
    first.write_bytes(b"unet")
    second.write_bytes(b"deeplab")

    rows = [
        {
            "model": "unet",
            "augmentation": "baseline",
            "best_validation_foreground_macro_iou": 0.22,
            "test_foreground_macro_iou": 0.28,
            "checkpoint": str(first),
        },
        {
            "model": "deeplabv3",
            "augmentation": "robust",
            "best_validation_foreground_macro_iou": 0.31,
            "test_foreground_macro_iou": 0.12,
            "checkpoint": str(second),
        },
    ]
    (matrix / "summary.json").write_text(json.dumps(rows), encoding="utf-8")

    selected = select_checkpoint(results)

    assert selected["model"] == "deeplabv3"
    assert selected["augmentation"] == "robust"
    assert selected["validation_foreground_macro_iou"] == 0.31
    assert (results / "selected-checkpoint" / "best.pt").read_bytes() == b"deeplab"
