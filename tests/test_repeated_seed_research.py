import numpy as np
import pytest

from surface_intelligence.evaluation.evaluation_config import evaluation_config
from surface_intelligence.evaluation.repeated_seed import hierarchical_bootstrap


def test_evaluation_config_uses_checkpoint_settings_without_mutating_input():
    config = {
        "training": {"image_size": 512, "batch_size": 8, "workers": 4, "epochs": 30},
        "data": {"format": "ade20k"},
    }
    checkpoint = {
        "training": {"image_size": 96, "batch_size": 4, "workers": 2, "epochs": 2}
    }

    result = evaluation_config(config, checkpoint)

    assert result["training"]["image_size"] == 96
    assert result["training"]["batch_size"] == 4
    assert result["training"]["workers"] == 2
    assert result["training"]["epochs"] == 30
    assert config["training"]["image_size"] == 512


def test_hierarchical_bootstrap_has_expected_counts_and_interval():
    values = np.array([[0.1, 0.2, 0.3], [0.2, 0.3, 0.4], [0.3, 0.4, 0.5]])
    result = hierarchical_bootstrap(values, np.random.default_rng(4), 1000)

    assert result["mean"] == pytest.approx(0.3)
    assert len(result["ci95"]) == 2
    assert result["seed_count"] == 3
    assert result["image_count"] == 3



def test_aggregate_repeated_seed_outputs_all_six_comparisons(tmp_path):
    import csv
    import json

    from surface_intelligence.evaluation.repeated_seed import aggregate_repeated_seeds

    models = ("unet", "deeplabv3")
    augmentations = ("baseline", "photometric", "robust")
    filenames = ("room_a.jpg", "room_b.jpg", "room_c.jpg")

    for seed in (21, 42):
        seed_dir = tmp_path / f"seed-{seed}"
        matrix_dir = seed_dir / "experiment-matrix"
        matrix_dir.mkdir(parents=True)
        (seed_dir / "selected-checkpoint").mkdir()
        (seed_dir / "selected-checkpoint" / "selection.json").write_text(
            json.dumps({
                "model": "unet",
                "augmentation": "baseline",
                "validation_foreground_macro_iou": 0.2,
            }),
            encoding="utf-8",
        )

        summary_rows = []
        for model in models:
            for augmentation in augmentations:
                summary_rows.append({
                    "model": model,
                    "augmentation": augmentation,
                    "test_foreground_macro_iou": 0.2,
                    "best_validation_foreground_macro_iou": 0.19,
                    "device": "cpu",
                    "train_images": 64,
                    "model_selection_images": 24,
                    "epochs": 2,
                    "image_size": 96,
                    "benchmark_latency_ms_mean": 25.0,
                    "benchmark_throughput_images_per_second": 40.0,
                })
                output = (
                    tmp_path / "full-heldout"
                    / f"seed-{seed}-{model}-{augmentation}"
                )
                output.mkdir(parents=True)
                metrics = {
                    "foreground_macro_iou": 0.2,
                    "foreground_macro_dice": 0.3,
                    "per_class": {
                        "wall": {"iou": 0.21, "dice": 0.31},
                        "floor": {"iou": 0.19, "dice": 0.29},
                    },
                }
                (output / "metrics.json").write_text(
                    json.dumps(metrics), encoding="utf-8"
                )
                with (output / "per-image-metrics.csv").open(
                    "w", encoding="utf-8", newline=""
                ) as handle:
                    writer = csv.DictWriter(
                        handle,
                        fieldnames=[
                            "filename",
                            "foreground_macro_iou",
                            "wall_iou",
                            "floor_iou",
                        ],
                    )
                    writer.writeheader()
                    for index, filename in enumerate(filenames):
                        writer.writerow({
                            "filename": filename,
                            "foreground_macro_iou": 0.1 + index * 0.1,
                            "wall_iou": 0.12 + index * 0.1,
                            "floor_iou": 0.08 + index * 0.1,
                        })
        (matrix_dir / "summary.json").write_text(
            json.dumps(summary_rows), encoding="utf-8"
        )

    result = aggregate_repeated_seeds(tmp_path, [21, 42], iterations=100)

    assert result["full_heldout_image_count"] == 3
    assert len(result["aggregate_rows"]) == 6
    assert len(result["paired_per_image_bootstrap"]) == 7
    assert (tmp_path / "aggregate" / "repeated-seed-summary.csv").is_file()
